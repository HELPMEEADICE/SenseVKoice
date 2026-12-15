//! WGPU adapters pinned to Vulkan. CubeCL registers each selector once per process.
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{
    DType, Device as BurnDevice, DeviceKind,
    wgpu::{
        WgpuBackend, WgpuSetup,
        wgpu::{self, DeviceType, Features},
    },
};

use sensevkoice_core::{Device, Precision};
use serde::Serialize;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Debug, Serialize)]
pub struct Adapter {
    pub index: usize,
    pub name: String,
    pub kind: String,
    pub backend: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
    pub pci_bus: String,
    pub fp16: bool,
    pub timestamps: bool,
    pub subgroups: bool,
    pub max_buffer_bytes: u64,
    pub max_storage_binding_bytes: u64,
    pub max_workgroup_invocations: u32,
}

pub struct Gpu {
    pub device: BurnDevice,
    /// Logical Vulkan device and queue registered with Burn, shared across opens.
    pub setup: WgpuSetup,
    pub name: String,
    pub precision: Precision,
}

struct Entry {
    adapter: Adapter,
    selector: DeviceKind,
    kind: DeviceType,
    initialized: Mutex<Option<(BurnDevice, WgpuSetup, bool)>>,
}

fn inventory() -> &'static [Entry] {
    static DEVICES: OnceLock<Vec<Entry>> = OnceLock::new();
    DEVICES.get_or_init(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let mut entries: Vec<Entry> = vec![];
        for gpu in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN)) {
            let info = gpu.get_info();
            let kind = info.device_type;
            // CubeCL selectors use the ordinal *within* a class, unlike public indices.
            let ordinal = entries.iter().filter(|e| e.kind == kind).count();
            let selector = match kind {
                DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu(ordinal),
                DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu(ordinal),
                DeviceType::VirtualGpu => DeviceKind::VirtualGpu(ordinal),
                DeviceType::Other => continue,
                DeviceType::Cpu => continue,
            };
            let features = gpu.features();
            let limits = gpu.limits();
            entries.push(Entry {
                adapter: Adapter {
                    index: entries.len(),
                    name: info.name,
                    kind: format!("{kind:?}"),
                    backend: format!("{:?}", info.backend),
                    vendor_id: info.vendor,
                    device_id: info.device,
                    driver: info.driver,
                    driver_info: info.driver_info,
                    pci_bus: info.device_pci_bus_id,
                    fp16: features.contains(Features::SHADER_F16),
                    timestamps: features.contains(Features::TIMESTAMP_QUERY),
                    subgroups: features.contains(Features::SUBGROUP),
                    max_buffer_bytes: limits.max_buffer_size,
                    max_storage_binding_bytes: limits.max_storage_buffer_binding_size,
                    max_workgroup_invocations: limits.max_compute_invocations_per_workgroup,
                },
                kind,
                selector,
                initialized: Mutex::new(None),
            });
        }
        entries
    })
}

pub fn list_devices() -> Result<Vec<Adapter>> {
    Ok(inventory().iter().map(|e| e.adapter.clone()).collect())
}

fn select(device: &Device, entries: &[Entry]) -> Result<usize> {
    match device {
        Device::Cpu => bail!("CPU is not a Vulkan adapter"),
        Device::Auto => [DeviceType::DiscreteGpu, DeviceType::IntegratedGpu]
            .iter()
            .find_map(|kind| entries.iter().position(|e| e.kind == *kind))
            .context("no physical Vulkan GPU found"),
        Device::Named(name) => {
            let needle = name.trim().to_lowercase();
            ensure!(!needle.is_empty(), "empty adapter name");
            let mut matched = entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.adapter.name.to_lowercase().contains(&needle));
            let (index, _) = matched
                .next()
                .with_context(|| format!("no Vulkan GPU matching {name}"))?;
            ensure!(
                matched.next().is_none(),
                "ambiguous GPU name {name}, specify an index"
            );
            Ok(index)
        }
        Device::Vulkan(index) => {
            ensure!(*index < entries.len(), "invalid Vulkan GPU index {index}");
            Ok(*index)
        }
    }
}

/// Pin the exact adapter and check the device features after initialization.
pub fn open(device: &Device, precision: Precision) -> Result<Gpu> {
    let entries = inventory();
    let entry = &entries[select(device, entries)?];
    let a = &entry.adapter;
    let mut state = entry
        .initialized
        .lock()
        .map_err(|_| anyhow::anyhow!("GPU initialization panicked"))?;

    let (device, setup, fp16) = match state.as_ref() {
        Some(result) => result.clone(),
        None => {
            let (device, setup) = BurnDevice::wgpu_options()
                .device_kind(entry.selector.clone())
                .graphics_api(WgpuBackend::Vulkan)
                .init_with_setup()?;
            let info = setup.adapter.get_info();
            ensure!(
                setup.backend == wgpu::Backend::Vulkan
                    && info.name == a.name
                    && info.device == a.device_id
                    && info.vendor == a.vendor_id
                    && info.device_pci_bus_id == a.pci_bus,
                "Vulkan adapter identity changed, restart process"
            );
            let supported = a.fp16
                && setup.device.features().contains(Features::SHADER_F16)
                && device.supports_dtype(DType::F16);
            *state = Some((device.clone(), setup.clone(), supported));
            (device, setup, supported)
        }
    };
    Ok(Gpu {
        device,
        setup,
        name: a.name.clone(),
        precision: if fp16 { precision } else { Precision::Fp32 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_selector() {
        for d in [
            Device::Auto,
            Device::Cpu,
            Device::Vulkan(0),
            Device::Named(" ".into()),
            Device::Named("GPU".into()),
        ] {
            assert!(select(&d, &[]).is_err());
        }
    }
    #[test]
    fn indices_are_public_indices() {
        for a in list_devices().unwrap() {
            assert_eq!(
                select(&Device::Vulkan(a.index), inventory()).unwrap(),
                a.index
            );
            assert_eq!(a.backend, "Vulkan");
            assert_ne!(a.kind, "Cpu");
        }
    }
}
