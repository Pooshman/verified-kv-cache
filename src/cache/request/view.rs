use crate::backend::PageBackend;
use crate::cache::request::lengths::Lengths;
use flux_rs::attrs::{invariant, refined_by, spec};

/// A request's base address together with its lengths.
///
/// The view borrows the manager, so the manager cannot prepare, commit,
/// release or shut down while a view is alive.
// refined by the lengths it shows: valid, prepared, reserved
#[refined_by(v: int, p: int, r: int)]
#[invariant(v <= p)]
#[invariant(p <= r)]
#[derive(Debug)]
pub struct KvView<'a, B: PageBackend> {
    pub(super) address: B::Address,
    #[field(&Lengths[v, p, r])]
    pub(super) lengths: &'a Lengths,
}

impl<'a, B: PageBackend> KvView<'a, B> {
    /// Where the request's memory starts.
    pub fn address(&self) -> B::Address {
        self.address
    }

    /// Bytes that hold committed data.
    #[spec(fn(&KvView<B>[@v, @p, @r]) -> usize[v])]
    pub fn valid(&self) -> usize {
        self.lengths.valid()
    }

    /// Bytes that are mapped, cleared and safe to use.
    #[spec(fn(&KvView<B>[@v, @p, @r]) -> usize[p])]
    pub fn prepared(&self) -> usize {
        self.lengths.prepared()
    }

    /// The most bytes the request may ever use.
    #[spec(fn(&KvView<B>[@v, @p, @r]) -> usize[r])]
    pub fn reserved(&self) -> usize {
        self.lengths.reserved()
    }
}
