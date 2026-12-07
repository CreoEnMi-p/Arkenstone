use crate::engine::{Colors, DISTINCT_LIMIT, DOUBLE_STOCK, HAND_LIMIT};

pub fn minimum_turns(
    cost: &Colors,
    bonus: &Colors,
    tokens: &Colors,
    bank: &Colors,
    gold: i64,
    reserve: i64,
) -> Option<i64> {
    let net: Colors = std::array::from_fn(|i| (cost[i] - bonus[i]).max(0));
    if net.iter().sum::<i64>() > HAND_LIMIT {
        return None;
    }
    let needed: Colors = std::array::from_fn(|i| (net[i] - tokens[i]).max(0));
    let shortfall = needed.iter().sum::<i64>() - gold;
    if shortfall <= 0 {
        return Some(1);
    }
    let caps: Colors = std::array::from_fn(|i| needed[i].min(bank[i]));
    if caps.iter().sum::<i64>() + reserve < shortfall {
        return None;
    }
    let doubles: Colors = std::array::from_fn(|i| {
        (needed[i] / 2).min(((bank[i] - DOUBLE_STOCK).div_euclid(2) + 1).max(0))
    });
    let mut best = shortfall + 1;
    let mut available = caps;
    visit_doubles(
        &doubles,
        &mut available,
        0,
        0,
        shortfall,
        reserve,
        &mut best,
    );
    Some(best)
}

fn visit_doubles(
    limits: &Colors,
    available: &mut Colors,
    color: usize,
    count: i64,
    shortfall: i64,
    reserve: i64,
    best: &mut i64,
) {
    if count + 1 >= *best {
        return;
    }
    let remaining = shortfall - 2 * count;
    if remaining <= 0 {
        *best = count + 1;
        return;
    }
    if color < limits.len() {
        for doubles in 0..=limits[color] {
            available[color] -= 2 * doubles;
            visit_doubles(
                limits,
                available,
                color + 1,
                count + doubles,
                shortfall,
                reserve,
                best,
            );
            available[color] += 2 * doubles;
        }
        return;
    }
    let earliest = ((remaining - reserve + DISTINCT_LIMIT - 1).div_euclid(DISTINCT_LIMIT)).max(0);
    for singles in earliest..(remaining + 1).min(*best - count) {
        let gathered =
            (singles * DISTINCT_LIMIT).min(available.iter().map(|&stock| stock.min(singles)).sum());
        let gold_turns = (remaining - gathered).max(0);
        if gold_turns <= reserve {
            *best = (*best).min(count + singles + gold_turns + 1);
        }
    }
}
