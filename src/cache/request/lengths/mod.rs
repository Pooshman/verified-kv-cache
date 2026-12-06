use flux_rs::attrs::{invariant, refined_by, spec};

mod error;
#[cfg(test)]
mod tests;

pub use error::LengthError;

#[refined_by(v: int, p: int, r: int)]
#[invariant(v <= p)]
#[invariant(p <= r)]
#[derive(Debug)]
pub struct Lengths {
    #[field(usize[v])]
    valid: usize,
    #[field(usize[p])]
    prepared: usize,
    #[field(usize[r])]
    reserved: usize,
}

// valid <= prepared <= reserved
impl Lengths {
    #[spec(fn(reserved: usize) -> Lengths[0, 0, reserved])]
    pub fn empty(reserved: usize) -> Self {
        Lengths {
            valid: 0,
            prepared: 0,
            reserved,
        }
    }

    // ok exactly when bytes fits in what is left of reserved
    // then prepared grows by bytes, otherwise nothing changes
    #[spec(fn(self: &strg Lengths[@v, @p, @r], bytes: usize) -> Result<(), LengthError>[#ok]
        ensures ok == (bytes <= r - p),
                self: Lengths[v, if ok { p + bytes } else { p }, r])]
    pub(super) fn add_prepared(&mut self, bytes: usize) -> Result<(), LengthError> {
        if bytes > usize::MAX - self.prepared {
            return Err(LengthError::Overflow);
        }
        let result = self.prepared + bytes;
        if result > self.reserved {
            return Err(LengthError::ExceedsReserved);
        }
        self.prepared = result;
        Ok(())
    }

    // ok exactly when bytes is between valid and prepared
    // then valid becomes bytes, otherwise nothing changes
    #[spec(fn(self: &strg Lengths[@v, @p, @r], bytes: usize) -> Result<(), LengthError>[#ok]
        ensures ok == (v <= bytes && bytes <= p),
                self: Lengths[if ok { bytes } else { v }, p, r])]
    pub(super) fn record_completed_prefix(&mut self, bytes: usize) -> Result<(), LengthError> {
        if bytes < self.valid {
            return Err(LengthError::ShrinksValid);
        }
        if bytes > self.prepared {
            return Err(LengthError::ExceedsPrepared);
        }
        self.valid = bytes;
        Ok(())
    }

    #[spec(fn(&Lengths[@v, @p, @r]) -> usize[v])]
    pub fn valid(&self) -> usize {
        self.valid
    }

    #[spec(fn(&Lengths[@v, @p, @r]) -> usize[p])]
    pub fn prepared(&self) -> usize {
        self.prepared
    }

    #[spec(fn(&Lengths[@v, @p, @r]) -> usize[r])]
    pub fn reserved(&self) -> usize {
        self.reserved
    }
}
