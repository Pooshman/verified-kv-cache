use flux_rs::attrs::{invariant, refined_by, spec};

#[derive(Debug, PartialEq, Eq)]
pub enum LengthError {
    Overflow,
    ExceedsValid,
    ExceedsPrepared,
    ExceedsReserved,
    ShrinksValid,
}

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
    pub(crate) fn add_prepared(&mut self, bytes: usize) -> Result<(), LengthError> {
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
    pub(crate) fn record_completed_prefix(&mut self, bytes: usize) -> Result<(), LengthError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_lengths_start_with_zero_usage() {
        let lengths = Lengths::empty(100);

        assert_eq!(lengths.reserved(), 100);
        assert_eq!(lengths.prepared(), 0);
        assert_eq!(lengths.valid(), 0);
    }

    #[test]
    fn prepared_can_grow_within_reservation() {
        let mut lengths = Lengths::empty(100);

        lengths.add_prepared(50).unwrap();
        lengths.add_prepared(20).unwrap();
        assert_eq!(lengths.prepared(), 70)
    }

    #[test]
    fn prepared_cannot_exceed_reservation() {
        let mut lengths = Lengths::empty(100);

        assert_eq!(lengths.add_prepared(200), Err(LengthError::ExceedsReserved));
        assert_eq!(lengths.prepared(), 0)
    }

    #[test]
    fn valid_cannot_exceed_prepared() {
        let mut lengths = Lengths::empty(100);

        assert_eq!(
            lengths.record_completed_prefix(120),
            Err(LengthError::ExceedsPrepared)
        );
        assert_eq!(lengths.valid(), 0)
    }

    #[test]
    fn valid_cannot_shrink() {
        let mut lengths = Lengths::empty(100);

        lengths.add_prepared(20).unwrap();
        lengths.record_completed_prefix(20).unwrap();
        assert_eq!(
            lengths.record_completed_prefix(10),
            Err(LengthError::ShrinksValid)
        );
        assert_eq!(lengths.valid(), 20);
    }

    #[test]
    fn valid_can_grow_within_prepared() {
        let mut lengths = Lengths::empty(100);

        lengths.add_prepared(70).unwrap();
        lengths.record_completed_prefix(30).unwrap();
        lengths.record_completed_prefix(50).unwrap();

        assert_eq!(lengths.valid(), 50);
        assert_eq!(lengths.prepared(), 70);
        assert_eq!(lengths.reserved(), 100);
    }

    #[test]
    fn prepared_growth_detects_overflow() {
        let mut lengths = Lengths::empty(usize::MAX);

        lengths.add_prepared(usize::MAX).unwrap();
        assert_eq!(lengths.add_prepared(1), Err(LengthError::Overflow));
        assert_eq!(lengths.prepared(), usize::MAX);
    }
}
