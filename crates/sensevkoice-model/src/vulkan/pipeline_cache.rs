//! Best-effort reuse of the driver's compute pipelines across recognizers.
//! Only use a private per-user cache directory. The payload is driver data.
use super::Gpu;
use ash::vk;
use std::{
    env, fs,
    hash::{DefaultHasher, Hasher},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: usize = 16 << 20;
const HEADER: usize = 32;

pub(super) struct Store {
    path: PathBuf,
    previous: Option<u64>,
}

fn directory() -> Option<PathBuf> {
    if let Some(path) = env::var_os("SVK_PIPELINE_CACHE_DIR") {
        let path = PathBuf::from(path);
        // An empty or relative value disables persistence.
        return path.is_absolute().then_some(path);
    }
    let root = if cfg!(windows) {
        PathBuf::from(env::var_os("LOCALAPPDATA")?)
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".cache")
            })
    };
    root.is_absolute()
        .then(|| root.join("sensevkoice").join("vulkan"))
}

fn checksum(data: &[u8]) -> u64 {
    // Detect interrupted writes and accidental corruption before entering
    // the driver. A change in Rust's hash implementation just causes a miss.
    let mut h = DefaultHasher::new();
    h.write(data);
    h.finish()
}

fn compatible(data: &[u8], p: &vk::PhysicalDeviceProperties) -> bool {
    (HEADER + 1..=LIMIT).contains(&data.len())
        && data[..4] == (HEADER as u32).to_le_bytes()
        && data[4..8] == 1u32.to_le_bytes()
        && data[8..12] == p.vendor_id.to_le_bytes()
        && data[12..16] == p.device_id.to_le_bytes()
        && data[16..32] == p.pipeline_cache_uuid
}

impl Store {
    pub fn for_gpu(gpu: &Gpu) -> Option<Self> {
        if !gpu.nvidia_tiles() {
            return None;
        }
        let p = &gpu.properties;
        let path = directory()?.join(format!(
            "v1-{:04x}-{:04x}-{:08x}-{}-{:?}.bin",
            p.vendor_id,
            p.device_id,
            p.driver_version,
            env::consts::ARCH,
            gpu.precision
        ));
        Some(Self {
            path,
            previous: None,
        })
    }

    fn read(&self, p: &vk::PhysicalDeviceProperties) -> Option<Vec<u8>> {
        let meta = self.path.symlink_metadata().ok()?;
        if !meta.is_file() || meta.len() > (LIMIT + 8) as u64 {
            return None;
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        fs::File::open(&self.path)
            .ok()?
            .take((LIMIT + 9) as u64)
            .read_to_end(&mut bytes)
            .ok()?;
        let n = bytes.len().checked_sub(8)?;
        if !compatible(&bytes[..n], p) || bytes[n..] != checksum(&bytes[..n]).to_le_bytes() {
            return None;
        }
        bytes.truncate(n);
        Some(bytes)
    }

    pub fn restored(&self) -> bool {
        self.previous.is_some()
    }

    pub fn restore(&mut self, gpu: &Gpu) -> Option<vk::PipelineCache> {
        let bytes = self.read(&gpu.properties)?;
        // SAFETY: this app's own vkGetPipelineCacheData output in the user's
        // trusted cache. Check size, checksum, version and device identity.
        // The driver consumes the data during this call.
        let cache = unsafe {
            gpu.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&bytes),
                None,
            )
        }
        .ok()?;
        self.previous = Some(checksum(&bytes));
        Some(cache)
    }

    pub fn save(&self, gpu: &Gpu, cache: vk::PipelineCache) {
        // SAFETY: Runtime owns this cache and all compilation has finished.
        let Ok(data) = (unsafe { gpu.device.get_pipeline_cache_data(cache) }) else {
            return;
        };
        if compatible(&data, &gpu.properties) {
            let hash = checksum(&data);
            if self.previous != Some(hash) {
                let _ = replace(&self.path, &data, hash);
            }
        }
    }
}

fn replace(path: &Path, data: &[u8], hash: u64) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let id = SERIAL.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}-{id}.tmp", std::process::id()));
    fs::create_dir_all(path.parent().unwrap())?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let write = file
        .write_all(data)
        .and_then(|_| file.write_all(&hash.to_le_bytes()));
    drop(file);
    let result = write.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_roundtrip_and_invalid_inputs() -> io::Result<()> {
        let dir = env::temp_dir().join(format!(
            "svk-cache-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir)?;
        let store = Store {
            path: dir.join("cache.bin"),
            previous: None,
        };
        let props = vk::PhysicalDeviceProperties {
            vendor_id: 0x10de,
            device_id: 123,
            pipeline_cache_uuid: [7; 16],
            ..Default::default()
        };
        let mut valid = [0u8; 48];
        valid[..4].copy_from_slice(&32u32.to_le_bytes());
        valid[4..8].copy_from_slice(&1u32.to_le_bytes());
        valid[8..12].copy_from_slice(&props.vendor_id.to_le_bytes());
        valid[12..16].copy_from_slice(&props.device_id.to_le_bytes());
        valid[16..32].copy_from_slice(&props.pipeline_cache_uuid);
        assert!(store.read(&props).is_none());
        replace(&store.path, &valid, checksum(&valid))?;
        assert_eq!(store.read(&props).unwrap(), valid);
        for i in [0, 4, 8, 12, 16] {
            let mut wrong = valid;
            wrong[i] ^= 1;
            replace(&store.path, &wrong, checksum(&wrong))?;
            assert!(store.read(&props).is_none());
        }
        replace(&store.path, &valid, checksum(&valid) ^ 1)?;
        assert!(store.read(&props).is_none());
        for n in [0, 7, 8, 24, HEADER, 47] {
            fs::write(&store.path, &valid[..n])?;
            assert!(store.read(&props).is_none());
        }
        fs::remove_file(&store.path)?;
        fs::remove_dir(dir)
    }
}
