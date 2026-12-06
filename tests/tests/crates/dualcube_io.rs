//! The tests of `dualcube_io`.

mod figure {
    use dualcube_io::figure::today;

    #[test]
    fn today_is_a_date() {
        let date = today();
        assert_eq!(date.len(), 10);
        assert!(date.starts_with("20"));
    }
}
