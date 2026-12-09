//! Run as an example in the pinned SplendoRust splendor-core package.
use splendor_core::{Action, ActionSet, GameState, Phase, Rng, data::eligible_nobles};

fn legal(state: &GameState) -> ActionSet {
    let mut actions = ActionSet::new();
    state.legal_actions(&mut actions);
    actions
}

fn main() {
    for seed in 0..10_000 {
        let mut state = GameState::new(2, seed).unwrap();
        let mut rng = Rng::new(seed);
        while !state.is_terminal() && state.turns() < 400 {
            let seat = state.current_player();
            let obs = state.observe(seat);
            let choices = legal(&state);
            if choices.is_empty() {
                break;
            }
            let player = obs.players[seat];
            if obs.phase == Phase::Main
                && eligible_nobles(obs.nobles, &player.bonuses) != 0
                && let Some(&take) = choices
                    .iter()
                    .find(|action| matches!(action, Action::Take(_)))
            {
                state.apply_action(take).unwrap();
                while state.turns() == obs.turns {
                    state.apply_action(legal(&state)[0]).unwrap();
                }
                let after = state.observe(seat);
                assert_eq!(after.players[seat].score, player.score + 3);
                println!(
                    "seed={seed} turn={} seat={} action={take:?} bonuses={:?} score={}->{}",
                    obs.turns + 1,
                    seat + 1,
                    player.bonuses,
                    player.score,
                    after.players[seat].score
                );
                return;
            }
            let buys: Vec<_> = choices
                .iter()
                .copied()
                .filter(|action| matches!(action, Action::BuyVisible(_) | Action::BuyReserved(_)))
                .collect();
            let pool = if buys.is_empty() {
                &choices[..]
            } else {
                &buys[..]
            };
            state.apply_action(pool[rng.index(pool.len())]).unwrap();
        }
    }
    panic!("no reachable rule divergence in the seed range");
}
