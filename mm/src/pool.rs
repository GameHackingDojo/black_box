use crate::os;

/// Default chunk size for a pre-allocated memory pool in the target process.
const CHUNK_SIZE: usize = 1024 * 1024; // 1 MB

/// Alignment for sub-allocations carved from a chunk.
const ALIGN: usize = 16;

/// System page size — mmap always allocates in page-size multiples.
const PAGE_SIZE: usize = 0x1000;

/// A pool-based memory allocator that manages memory in the target process.
///
/// # Clone semantics
/// Deep-cloning the pool copies the bookkeeping metadata but does **not**
/// duplicate the target-process allocations – the clone refers to the same
/// physical chunks as the original.  This is acceptable because the pool is
/// only ever used through [`crate::MemoryPool`] held by a single [`Dbg`]
/// instance, and cloning exists only to support the `#[derive(Clone)]` on
/// `Dbg` (which is rarely used in practice).
///
/// Instead of issuing a separate `mmap` syscall for every allocation (which
/// scatters memory across the target's address space), this allocator
/// pre-allocates large chunks and sub-allocates from them.  Sub-allocations
/// within the same chunk are physically close together.
///
/// The free list uses best-fit to minimise fragmentation.
pub struct MemoryPool {
    chunks: Vec<PoolChunk>,
    allocations: Vec<(u64, usize)>,
}

#[derive(Clone)]
struct PoolChunk {
    base: u64,
    size: usize,
    free_blocks: Vec<FreeBlock>,
}

#[derive(Clone)]
struct FreeBlock {
    offset: usize,
    size: usize,
}

impl Default for MemoryPool {
    fn default() -> Self { Self::new() }
}

impl Clone for MemoryPool {
    fn clone(&self) -> Self {
        MemoryPool {
            chunks: self.chunks.clone(),
            allocations: self.allocations.clone(),
        }
    }
}

impl MemoryPool {
    pub fn new() -> Self {
        MemoryPool { chunks: Vec::new(), allocations: Vec::new() }
    }

    /// Allocate `size` bytes from the pool.
    ///
    /// If no existing chunk has room, a new chunk is allocated in the target
    /// process via ptrace syscall injection.
    pub fn allocate(&mut self, pid: i32, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
        let size = size.max(1).next_multiple_of(ALIGN);

        for chunk in &mut self.chunks {
            if let Some(addr) = chunk.alloc(size) {
                self.allocations.push((addr, size));
                return Ok(addr);
            }
        }

        let chunk_size = CHUNK_SIZE.max(size);
        let base = os::allocate_paused(pid, chunk_size, None)?;
        let mut chunk = PoolChunk::new(base, chunk_size);
        let addr = chunk.alloc(size).expect("fresh chunk must fit allocation");
        self.chunks.push(chunk);
        self.allocations.push((addr, size));
        Ok(addr)
    }

    /// Allocate `size` bytes near a target address.
    ///
    /// Tries to allocate from existing chunks first. If none have room, a new
    /// chunk is allocated near the target address so that relative jumps/calls
    /// (±2 GB) from the target address can reach the allocation.
    pub fn allocate_near(&mut self, pid: i32, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
        let size = size.max(1).next_multiple_of(ALIGN);

        for chunk in &mut self.chunks {
            if let Some(addr) = chunk.alloc(size) {
                self.allocations.push((addr, size));
                return Ok(addr);
            }
        }

        let chunk_size = CHUNK_SIZE.max(size);
        // First try to allocate a full chunk near the target.
        let base = match os::try_allocate_near(pid, target_addr, chunk_size) {
            Some(addr) => addr,
            None => {
                // No room for a full chunk near the target — try the
                // exact size instead, so at least the first sub-allocation
                // is within range.
                match os::try_allocate_near(pid, target_addr, size) {
                    Some(addr) => {
                        // Use the page-aligned size so the chunk can fit
                        // subsequent sub-allocations from the same page.
                        let actual_size = size.next_multiple_of(PAGE_SIZE);
                        let mut chunk = PoolChunk::new(addr, actual_size);
                        let a = chunk.alloc(size).expect("fresh chunk must fit allocation");
                        self.chunks.push(chunk);
                        self.allocations.push((a, size));
                        return Ok(a);
                    }
                    None => os::allocate_paused(pid, chunk_size, Some(target_addr))?,
                }
            }
        };
        let mut chunk = PoolChunk::new(base, chunk_size);
        let addr = chunk.alloc(size).expect("fresh chunk must fit allocation");
        self.chunks.push(chunk);
        self.allocations.push((addr, size));
        Ok(addr)
    }

    /// Free a previously allocated block by its address.
    ///
    /// If the containing chunk becomes completely free it is munmap'd and
    /// removed from the pool.
    pub fn deallocate(&mut self, pid: i32, addr: u64) -> Result<(), Box<dyn std::error::Error>> {
        let pos = self.allocations.iter().position(|&(a, _)| a == addr).ok_or_else(|| format!("allocation at {:#x} not found", addr))?;
        let (_, size) = self.allocations.remove(pos);

        let chunk_idx = self.chunks.iter().position(|c| addr >= c.base && addr < c.base + c.size as u64).ok_or_else(|| format!("chunk for {:#x} not found", addr))?;
        let chunk = &mut self.chunks[chunk_idx];
        let offset = (addr - chunk.base) as usize;
        chunk.free(offset, size);

        if chunk.is_completely_free() {
            let chunk = self.chunks.remove(chunk_idx);
            if let Err(e) = os::deallocate_paused(pid, chunk.base, chunk.size) {
                eprintln!("[pool] deallocate_paused chunk {:#x} failed: {e}", chunk.base);
            }
        }

        Ok(())
    }

    /// Return all currently tracked sub-allocations.
    pub fn allocations(&self) -> &[(u64, usize)] {
        &self.allocations
    }

    /// Free every chunk and clear all tracked allocations.
    ///
    /// Chunks are munmap'd in the target process; individual sub-allocations
    /// are not separately freed (the entire chunk is released at once).
    pub fn free_all(&mut self, pid: i32) {
        for chunk in self.chunks.drain(..) {
            if let Err(e) = os::deallocate_paused(pid, chunk.base, chunk.size) {
                eprintln!("[pool] free_all: deallocate_paused chunk {:#x} failed: {e}", chunk.base);
            }
        }
        self.allocations.clear();
    }

    /// Merge another pool's state into this one.
    ///
    /// Takes ownership of `other`'s chunks and allocation records so that
    /// this pool becomes aware of allocations made through `other`.
    /// Used after a script's Dbg clone to sync state back to the global Dbg.
    pub fn merge(&mut self, other: &mut Self) {
        self.chunks.extend(other.chunks.drain(..));
        self.allocations.extend(other.allocations.drain(..));
    }
}

// ── PoolChunk ──────────────────────────────────────────────────────────

impl PoolChunk {
    fn new(base: u64, size: usize) -> Self {
        PoolChunk { base, size, free_blocks: vec![FreeBlock { offset: 0, size }] }
    }

    /// Carve `size` bytes from the chunk using best-fit.
    fn alloc(&mut self, size: usize) -> Option<u64> {
        let mut best_idx = None;
        let mut best_size = usize::MAX;
        for (i, block) in self.free_blocks.iter().enumerate() {
            if block.size >= size && block.size < best_size {
                best_size = block.size;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let block = self.free_blocks.remove(idx);
        let addr = self.base + block.offset as u64;
        if block.size > size {
            self.free_blocks.push(FreeBlock { offset: block.offset + size, size: block.size - size });
        }
        Some(addr)
    }

    /// Return a range back to the free list, merging adjacent free blocks.
    fn free(&mut self, offset: usize, size: usize) {
        let mut merged_offset = offset;
        let mut merged_size = size;

        self.free_blocks.retain(|b| {
            if b.offset + b.size == merged_offset {
                merged_offset = b.offset;
                merged_size += b.size;
                false
            } else if merged_offset + merged_size == b.offset {
                merged_size += b.size;
                false
            } else {
                true
            }
        });

        self.free_blocks.push(FreeBlock { offset: merged_offset, size: merged_size });
    }

    fn is_completely_free(&self) -> bool {
        self.free_blocks.len() == 1 && self.free_blocks[0].offset == 0 && self.free_blocks[0].size == self.size
    }
}
