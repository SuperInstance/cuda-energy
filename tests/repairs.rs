use cuda_energy::*;

#[test]
fn bad_amounts_are_refused() {
    let mut b = EnergyBudget::new(100.0, 1.0);
    for bad in [f64::NAN, f64::INFINITY, -50.0] {
        assert!(!b.consume(bad), "{bad}");
    }
    assert_eq!(b.current_atp, 100.0);
    b.current_atp = f64::NAN;
    assert!(b.is_depleted());
    assert!(!b.consume(1.0));
    let empty = EnergyBudget::new(f64::NAN, 1.0);
    assert!(empty.is_depleted());
    assert_eq!(empty.ratio(), 0.0);
}

#[test]
fn tick_leaves_the_stored_rate() {
    let mut f = FleetEnergy::new();
    f.add_agent("a", 1e6, 10.0);
    f.agents.get_mut("a").unwrap().consume(9e5);
    for _ in 0..100 {
        f.tick(14.0);
    }
    assert_eq!(f.agents["a"].generation_rate, 10.0);
}

#[test]
fn pool_is_not_lost() {
    let mut f = FleetEnergy::new();
    f.add_agent("full", 100.0, 0.0);
    f.shared_pool = 50.0;
    assert_eq!(f.request_energy("nobody", 10.0), 0.0);
    assert_eq!(f.request_energy("full", 10.0), 0.0);
    f.distribute("full", 10.0);
    assert!(!f.distribute("full", -10.0));
    assert!(!f.distribute("full", f64::NAN));
    assert_eq!(f.shared_pool, 50.0);
    f.agents.get_mut("full").unwrap().consume(4.0);
    assert_eq!(f.request_energy("full", 10.0), 4.0);
    assert_eq!(f.shared_pool, 46.0);
}

#[test]
fn unknown_readings_are_not_healthy() {
    let mut a = ApoptosisProtocol::new();
    a.patience_ticks = 1;
    assert!(a.check(f64::NAN, 1.0));
    let mut m = EpigeneticMemory::new();
    m.reinforce("x", f64::NAN);
    assert_eq!(m.weight("x"), 0.0);
}

/// Random transfers and ticks against a ledger kept here.
#[test]
fn random_runs_keep_the_books() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    for _ in 0..200 {
        let mut f = FleetEnergy::new();
        f.shared_generation_rate = rnd(5) as f64;
        let rate = rnd(20) as f64;
        f.add_agent("a", 100.0, rate);
        let (mut atp, mut pool) = (100.0f64, 0.0f64);
        for _ in 0..50 {
            let amount = rnd(80) as f64;
            match rnd(3) {
                0 => {
                    let ok = atp - amount >= -50.0;
                    assert_eq!(f.agents.get_mut("a").unwrap().consume(amount), ok);
                    if ok {
                        atp -= amount;
                    }
                }
                1 => {
                    let moved = amount.min(pool).min(100.0 - atp);
                    assert!((f.request_energy("a", amount) - moved).abs() < 1e-9);
                    atp += moved;
                    pool -= moved;
                }
                _ => {
                    let hour = rnd(24) as f64;
                    let angle = (hour - 2.0) / 24.0 * std::f64::consts::TAU;
                    let rest = 0.1 + 0.9 * (angle.cos() + 1.0) / 2.0;
                    f.tick(hour);
                    atp += (rate * (0.5 + 0.5 * rest)).min(100.0 - atp);
                    pool += f.shared_generation_rate;
                }
            }
            assert!((f.agents["a"].current_atp - atp).abs() < 1e-6);
            assert!((f.shared_pool - pool).abs() < 1e-6);
        }
    }
}
