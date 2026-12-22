//! Tests for the [`Boolean`] trait.

use crate::dtype::traits::Boolean;

#[test]
fn truth_table() {
    let cases = [
        (false, false, false, false, false, true),
        (false, true, false, true, true, true),
        (true, false, false, true, true, false),
        (true, true, true, true, false, false),
    ];

    for (a, b, and, or, xor, not_a) in cases {
        assert_eq!(Boolean::and(a, b), and);
        assert_eq!(Boolean::or(a, b), or);
        assert_eq!(Boolean::xor(a, b), xor);
        assert_eq!(Boolean::not(a), not_a);
    }

    const {
        assert!(!<bool as Boolean>::FALSE);
        assert!(<bool as Boolean>::TRUE);
    }
}
