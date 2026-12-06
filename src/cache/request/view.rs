use crate::backend::PageBackend;
use crate::cache::request::lengths::Lengths;

/// A request's base address together with its lengths.
///
/// The view borrows the manager, so the manager cannot prepare, commit,
/// release or shut down while a view is alive.
#[derive(Debug)]
pub struct KvView<'a, B: PageBackend> {
    pub(super) address: B::Address,
    pub(super) lengths: &'a Lengths,
}

impl<'a, B: PageBackend> KvView<'a, B> {
    /// Where the request's memory starts.
    pub fn address(&self) -> B::Address {
        self.address
    }

    /// Bytes that hold committed data.
    pub fn valid(&self) -> usize {
        self.lengths.valid()
    }

    /// Bytes that are mapped, cleared and safe to use.
    pub fn prepared(&self) -> usize {
        self.lengths.prepared()
    }

    /// The most bytes the request may ever use.
    pub fn reserved(&self) -> usize {
        self.lengths.reserved()
    }
}
