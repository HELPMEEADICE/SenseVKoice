//! Dynamically loaded Vulkan. Each session owns its device and compute queue.
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use sensevkoice_core::{Device, Precision};
use serde::Serialize;
use std::sync::{Arc, Mutex};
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

struct Instance {
    raw: ash::Instance,
    _loader: ash::Entry,
    version: u32,
}
impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: all logical devices are destroyed before their owning instance.
        unsafe { self.raw.destroy_instance(None) }
    }
}
pub struct Gpu {
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub submit_lock: Mutex<()>,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub properties: vk::PhysicalDeviceProperties,
    pub timestamp_bits: u32,
    pub subgroup: u32,
    min_subgroup_size: u32,
    pub dot: bool,
    pub subgroup_f16: bool,
    pub name: String,
    pub precision: Precision,
    portable: bool,
    _instance: Instance,
}
impl Gpu {
    /// Diagnostic portable execution preserves device identity and precision.
    pub fn nvidia_tiles(&self) -> bool {
        !self.portable && self.properties.vendor_id == 0x10de
    }

    /// Intel projection modules target Vulkan 1.2 / SPIR-V 1.5. The
    /// instance may negotiate a lower version than the hardware advertises.
    pub fn supports_intel_subgroups(&self) -> bool {
        !self.portable
            && self.properties.vendor_id == 0x8086
            && self._instance.version.min(self.properties.api_version) >= vk::API_VERSION_1_2
            && self.subgroup >= 8
    }

    /// SPIR-V 1.6 dot kernels may use a smaller subgroup than the default.
    /// Every broadcast index 0..7 must name an active invocation.
    pub fn supports_intel_int8(&self) -> bool {
        self.supports_intel_subgroups()
            && self.precision == Precision::Fp16
            && self.dot
            && self.min_subgroup_size >= 8
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: the final owner drops after all child resources and queue users.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
    }
}
struct Entry {
    adapter: Adapter,
    id: vk::PhysicalDevice,
    family: u32,
    bits: u32,
    subgroup: u32,
    min_subgroup_size: u32,
    dot: bool,
    subgroup_f16: bool,
    properties: vk::PhysicalDeviceProperties,
}

fn inventory() -> Result<(Instance, Vec<Entry>)> {
    // SAFETY: load the system Vulkan library, keep it alive with its instance.
    // Every query uses a physical device returned by that instance. Only chain
    // feature structures promoted to the negotiated core version.
    unsafe {
        let loader = ash::Entry::load().context("load Vulkan")?;
        let version = loader
            .try_enumerate_instance_version()?
            .unwrap_or(vk::API_VERSION_1_0)
            .min(vk::API_VERSION_1_3);
        ensure!(version >= vk::API_VERSION_1_1, "Vulkan 1.1 required");
        let app = vk::ApplicationInfo::default()
            .api_version(version)
            .application_name(c"SenseVKoice");
        let raw = loader.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let owner = Instance {
            raw,
            _loader: loader,
            version,
        };
        let i = &owner.raw;
        let mut entries = Vec::new();
        for id in i.enumerate_physical_devices()? {
            let p = i.get_physical_device_properties(id);
            let v = p.api_version.min(version);
            if v < vk::API_VERSION_1_1 {
                continue;
            }
            let kind = match p.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => "DiscreteGpu",
                vk::PhysicalDeviceType::INTEGRATED_GPU => "IntegratedGpu",
                vk::PhysicalDeviceType::VIRTUAL_GPU => "VirtualGpu",
                _ => continue,
            };
            let queues = i.get_physical_device_queue_family_properties(id);
            let Some((family, q)) = queues
                .iter()
                .enumerate()
                .filter(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .min_by_key(|(_, q)| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            else {
                continue;
            };
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let pci = i
                .enumerate_device_extension_properties(id)?
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::pci_bus_info::NAME));
            let mut groups = vk::PhysicalDeviceSubgroupProperties::default();
            let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut props = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut groups)
                .push_next(&mut maintenance);
            if pci {
                props = props.push_next(&mut bus)
            }
            if v >= vk::API_VERSION_1_2 {
                props = props.push_next(&mut driver)
            }
            if v >= vk::API_VERSION_1_3 {
                props = props.push_next(&mut control);
            }
            i.get_physical_device_properties2(id, &mut props);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default();
            if v >= vk::API_VERSION_1_2 {
                features = features.push_next(&mut f11).push_next(&mut f12)
            }
            if v >= vk::API_VERSION_1_3 {
                features = features.push_next(&mut f13)
            }
            i.get_physical_device_features2(id, &mut features);
            let subgroup = if groups
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && groups.supported_operations.contains(
                    vk::SubgroupFeatureFlags::ARITHMETIC
                        | vk::SubgroupFeatureFlags::SHUFFLE
                        | vk::SubgroupFeatureFlags::BALLOT,
                ) {
                groups.subgroup_size
            } else {
                0
            };
            let adapter = Adapter {
                index: entries.len(),
                kind: kind.into(),
                backend: "Vulkan".into(),
                name: p.device_name_as_c_str()?.to_string_lossy().into_owned(),
                vendor_id: p.vendor_id,
                device_id: p.device_id,
                driver: driver
                    .driver_name_as_c_str()?
                    .to_string_lossy()
                    .into_owned(),
                driver_info: driver
                    .driver_info_as_c_str()?
                    .to_string_lossy()
                    .into_owned(),
                pci_bus: if pci {
                    format!(
                        "{:04x}:{:02x}:{:02x}.{}",
                        bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
                    )
                } else {
                    String::new()
                },
                fp16: f12.shader_float16 != 0 && f11.storage_buffer16_bit_access != 0,
                timestamps: q.timestamp_valid_bits > 0,
                subgroups: subgroup > 0,
                max_buffer_bytes: maintenance.max_memory_allocation_size,
                max_storage_binding_bytes: p.limits.max_storage_buffer_range.into(),
                max_workgroup_invocations: p.limits.max_compute_work_group_invocations,
            };
            entries.push(Entry {
                adapter,
                id,
                family: family as u32,
                bits: q.timestamp_valid_bits,
                subgroup,
                min_subgroup_size: control.min_subgroup_size,
                subgroup_f16: f12.shader_subgroup_extended_types != 0,
                dot: f13.shader_integer_dot_product != 0,
                properties: p,
            });
        }
        Ok((owner, entries))
    }
}
pub fn list_devices() -> Result<Vec<Adapter>> {
    match inventory() {
        Ok((_, entries)) => Ok(entries.into_iter().map(|e| e.adapter).collect()),
        Err(e)
            if e.is::<ash::LoadingError>()
                || e.downcast_ref::<vk::Result>()
                    == Some(&vk::Result::ERROR_INCOMPATIBLE_DRIVER) =>
        {
            Ok(vec![])
        }
        Err(e) => Err(e),
    }
}
fn select(device: &Device, entries: &[Entry]) -> Result<usize> {
    match device {
        Device::Cpu => bail!("CPU is not a Vulkan adapter"),
        Device::Auto => ["DiscreteGpu", "IntegratedGpu"]
            .iter()
            .find_map(|kind| entries.iter().position(|e| e.adapter.kind == *kind))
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

pub fn open(device: &Device, precision: Precision) -> Result<Arc<Gpu>> {
    let (owner, entries) = inventory()?;
    let e = &entries[select(device, &entries)?];
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(e.family)
        .queue_priorities(&priorities)];
    let mut f11 =
        vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(e.adapter.fp16);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(e.adapter.fp16)
        .shader_subgroup_extended_types(e.subgroup_f16);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(e.dot);
    let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
    let v = owner.version.min(e.properties.api_version);
    if v >= vk::API_VERSION_1_2 {
        info = info.push_next(&mut f11).push_next(&mut f12)
    }
    if v >= vk::API_VERSION_1_3 {
        info = info.push_next(&mut f13)
    }
    // SAFETY: select from the same live inventory and enable only queried features.
    // Queue zero belongs to the requested compute family and stays with the device.
    unsafe {
        let memory = owner.raw.get_physical_device_memory_properties(e.id);
        let device = owner.raw.create_device(e.id, &info, None)?;
        Ok(Arc::new(Gpu {
            queue: device.get_device_queue(e.family, 0),
            device,
            memory,
            family: e.family,
            submit_lock: Mutex::new(()),
            properties: e.properties,
            subgroup: e.subgroup,
            min_subgroup_size: e.min_subgroup_size,
            dot: e.dot,
            subgroup_f16: e.subgroup_f16,
            timestamp_bits: e.bits,
            name: e.adapter.name.clone(),
            precision: if e.adapter.fp16 {
                precision
            } else {
                Precision::Fp32
            },
            portable: std::env::var_os("SVK_PORTABLE").is_some(),
            _instance: owner,
        }))
    }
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
                select(&Device::Vulkan(a.index), &inventory().unwrap().1).unwrap(),
                a.index
            );
            assert_eq!(a.backend, "Vulkan");
            assert_ne!(a.kind, "Cpu");
        }
    }
}
