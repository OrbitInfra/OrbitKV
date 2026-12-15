//! Native registrations sharing each pinned allocation and physical pool pin.
use super::*;

pub(super) type MemoryRegistration = Mutex<std::sync::Weak<orbite::HostMemory>>;
pub(super) type PoolRegistration = Arc<orbite::cuda::local_copy::PinnedHostRegistration>;

pub(super) fn pin(backing: &Arc<PinnedMemory>) -> Result<PoolRegistration, String> {
    // SAFETY: backing owns the physical CUDA pin until the last local loan.
    unsafe {
        orbite::cuda::local_copy::PinnedHostRegistration::from_raw_parts(
            backing.as_non_null(),
            backing.size(),
            backing.clone(),
        )
    }
    .map_err(|error| error.to_string())
}

impl PinnedMemoryPool {
    /// Returns the single canonical `orbite::HostMemory` covering the entire
    /// backing slab of this pool so persistent `LocalOnly` slab registrations
    /// and sub-range `RemoteRead` exports share the same OrbiTE owner without
    /// `RegistrationConflict`.
    ///
    /// # Safety
    /// Callers must retain the individual `PinnedAllocation`s covering every
    /// in-flight sub-range through physical drain (and leak them on unquiesced
    /// teardown) so allocator slots are never reused while DMA is active.
    pub(crate) unsafe fn orbite_slab_memory(&self) -> orbite::Result<Arc<orbite::HostMemory>> {
        let mut cached = self.slab_memory.lock();
        if let Some(memory) = cached.upgrade() {
            return Ok(memory);
        }
        // SAFETY: `self.backing` owns the physical mapping for the lifetime of
        // the returned `HostMemory`, and `self._local_pin` retains the CUDA pin.
        let memory = Arc::new(unsafe {
            orbite::HostMemory::from_cuda_registered_parts(
                self.backing.as_non_null(),
                self.backing.size(),
                self.backing.clone(),
                self._local_pin.clone(),
            )?
        });
        *cached = Arc::downgrade(&memory);
        Ok(memory)
    }
}

impl PinnedAllocation {
    /// Returns the canonical pool-wide `orbite::HostMemory` backing this
    /// allocation, used by `TransferEngine` for zero-syscall persistent
    /// `LocalOnly` slab reuse and conflict-free sub-range `RemoteRead` exports.
    ///
    /// # Safety
    /// Callers must retain this `Arc<PinnedAllocation>` through physical drain
    /// and coordinate external CPU/CUDA accesses on its sub-range.
    pub(crate) unsafe fn orbite_pool_slab(&self) -> orbite::Result<Arc<orbite::HostMemory>> {
        // SAFETY: forwarded to `PinnedMemoryPool::orbite_slab_memory`.
        unsafe { self.pool.orbite_slab_memory() }
    }

    /// Shares this allocation and its access lock with OrbiTE registrations.
    /// Retaining the returned memory keeps this exact allocator slot occupied,
    /// even after the allocator, registration or batch handle is dropped.
    ///
    /// # Safety
    /// Until the last returned memory, registration and admitted transfer releases
    /// this allocation, coordinate all external CPU, CUDA and process accesses
    /// with OrbiTE. No conflicting Rust references or unsynchronized device
    /// accesses may remain. All OrbiTE aliases must be obtained through this
    /// method so they share the same access lock.
    pub unsafe fn orbite_memory(self: &Arc<Self>) -> orbite::Result<Arc<orbite::HostMemory>> {
        let mut cached = self._engine_memory.lock();
        if let Some(memory) = cached.upgrade() {
            return Ok(memory);
        }
        let length = usize::try_from(self.size_bytes()).map_err(|_| orbite::Error::InvalidRange)?;
        // SAFETY: this Arc retains the actual allocation and its pinned pool;
        // its Drop is the only path returning this slot to the allocator. The
        // caller coordinates accesses outside the shared OrbiTE lock.
        let memory = Arc::new(unsafe {
            orbite::HostMemory::from_cuda_registered_parts(
                self.ptr,
                length,
                self.clone(),
                self.pool._local_pin.clone(),
            )?
        });
        *cached = Arc::downgrade(&memory);
        Ok(memory)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/memory/orbite.rs"]
mod orbite_tests;
