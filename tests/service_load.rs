use rstorch::{
    inference::{Error, Session, SessionConfig},
    nn::{Linear, Parameter},
};
use std::sync::Barrier;

fn layer(sign: f32) -> Linear {
    let model = Linear::new(2, 2, false);
    model
        .weight
        .data()
        .set_data(vec![sign, 0., 0., -sign])
        .unwrap();
    model
}

#[test]
fn no_torn_responses_across_concurrent_reloads() {
    const HANDLERS: usize = 8;
    let start = Barrier::new(HANDLERS + 1);
    let session = Session::new(layer(1.), SessionConfig::new(&[2], &[2], 2, HANDLERS)).unwrap();
    std::thread::scope(|scope| {
        for _ in 0..HANDLERS {
            scope.spawn(|| {
                start.wait();
                for _ in 0..500 {
                    let result = session.predict(&[1., 2., 3., 4.]).unwrap();
                    assert!(result == [1., -2., 3., -4.] || result == [-1., 2., -3., 4.]);
                    assert_eq!(session.predict(&[f32::NAN, 0.]), Err(Error::InvalidInput));
                }
            });
        }
        start.wait();
        for i in 0..100 {
            session
                .reload(layer(if i % 2 == 0 { -1. } else { 1. }))
                .unwrap();
            assert!(session.reload(layer(f32::INFINITY)).is_err());
        }
    });
    assert_eq!(session.predict(&[3., 4.]).unwrap(), [3., -4.]);
}
