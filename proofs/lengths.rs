#[flux::refined_by(v: int, p: int, r: int)]
#[flux::invariant(v <= p)]
#[flux::invariant(p <= r)]
pub struct Lengths {
    #[flux::field(usize[v])]
    valid: usize,
    #[flux::field(usize[p])]
    prepared: usize,
    #[flux::field(usize[r])]
    reserved: usize,
}

#[flux::sig(fn(r: usize) -> Lengths[0, 0, r])]
pub fn empty(r: usize) -> Lengths {
    Lengths { valid: 0, prepared: 0, reserved: r }
}

#[flux::sig(fn(s: &Lengths[@v, @p, @r]) -> usize[v])]
pub fn readable_bytes(s: &Lengths) -> usize {
    s.valid
}

#[flux::sig(fn(s: &strg Lengths[@v, @p, @r], n: usize{v <= n && n <= p})
    ensures s: Lengths[n, p, r])]
pub fn record_completed_prefix(s: &mut Lengths, n: usize) {
    s.valid = n;
}

#[flux::sig(fn(s: &Lengths[@v, @p, @r]) -> usize[p])]
pub fn prepared_bytes(s: &Lengths) -> usize {
    s.prepared
}

#[flux::sig(fn(s: &Lengths[@v, @p, @r]) -> usize[r])]
pub fn reserved_bytes(s: &Lengths) -> usize {
    s.reserved
}
