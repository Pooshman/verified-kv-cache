#![allow(unexpected_cfgs)]
#![cfg_attr(flux, feature(step_trait))]

#[cfg(all(test, feature = "cuda"))]
mod vmm;

/// Tracks the byte offsets of a request's virtual KV-cache reservation:
/// `valid <= prepared <= reserved`.
#[cfg_attr(flux, flux::refined_by(v: int, p: int, r: int))]
#[cfg_attr(flux, flux::invariant(v <= p))]
#[cfg_attr(flux, flux::invariant(p <= r))]
#[derive(Debug, PartialEq, Eq)]
pub struct Lengths {
    #[cfg_attr(flux, flux::field(usize[v]))]
    valid: usize,
    #[cfg_attr(flux, flux::field(usize[p]))]
    prepared: usize,
    #[cfg_attr(flux, flux::field(usize[r]))]
    reserved: usize,
}

impl Lengths {
    #[cfg_attr(flux, flux::sig(fn(r: usize) -> Lengths[0, 0, r]))]
    pub fn empty(r: usize) -> Self {
        Self {
            valid: 0,
            prepared: 0,
            reserved: r,
        }
    }

    #[cfg_attr(flux, flux::sig(fn(&Lengths[@v, @p, @r]) -> usize[v]))]
    pub fn readable_bytes(&self) -> usize {
        self.valid
    }

    #[cfg_attr(flux, flux::sig(fn(&Lengths[@v, @p, @r]) -> usize[p]))]
    pub fn prepared_bytes(&self) -> usize {
        self.prepared
    }

    #[cfg_attr(flux, flux::sig(fn(&Lengths[@v, @p, @r]) -> usize[r]))]
    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    #[cfg_attr(
        flux,
        flux::sig(fn(self: &strg Lengths[@v, @p, @r], page_bytes: usize{p + page_bytes <= r})
            ensures self: Lengths[v, p + page_bytes, r])
    )]
    pub fn record_prepared_page(&mut self, page_bytes: usize) {
        self.prepared += page_bytes;
    }

    #[cfg_attr(
        flux,
        flux::sig(fn(self: &strg Lengths[@v, @p, @r], n: usize{v <= n && n <= p})
            ensures self: Lengths[n, p, r])
    )]
    pub fn record_completed_prefix(&mut self, n: usize) {
        self.valid = n;
    }
}
