//! Build against the pinned splendor-core and splendor-agents packages.
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use splendor_agents::{Agent, SearchConfig, neural_search::NeuralAgent, transfer::Model};
use splendor_core::{
    Action, ActionSet, GameState, Observation, Phase, Source,
    data::{CARDS, NOBLES},
};
use std::{
    io::{self, BufRead, Write},
    time::Instant,
};

fn encode(action: Action) -> [u8; 7] {
    let mut x = [0; 7];
    let (tag, slot) = match action {
        Action::Take(q) => {
            x[1..6].copy_from_slice(&q);
            (0, None)
        }
        Action::ReserveVisible(i) => (1, Some(i)),
        Action::ReserveDeck(i) => (2, Some(i)),
        Action::BuyVisible(i) => (3, Some(i)),
        Action::BuyReserved(i) => (4, Some(i)),
        Action::Pay(q) => {
            x[1..6].copy_from_slice(&q);
            (5, None)
        }
        Action::Return(q) => {
            x[1..].copy_from_slice(&q);
            (6, None)
        }
        Action::Noble(i) => (7, Some(i)),
    };
    x[0] = tag;
    if let Some(slot) = slot {
        x[1] = slot;
    }
    x
}

fn decode(x: [u8; 7]) -> Result<Action, String> {
    let action = match x[0] {
        0 => Action::Take(x[1..6].try_into().unwrap()),
        1 => Action::ReserveVisible(x[1]),
        2 => Action::ReserveDeck(x[1]),
        3 => Action::BuyVisible(x[1]),
        4 => Action::BuyReserved(x[1]),
        5 => Action::Pay(x[1..6].try_into().unwrap()),
        6 => Action::Return(x[1..].try_into().unwrap()),
        7 => Action::Noble(x[1]),
        _ => return Err("unknown wire action".into()),
    };
    if x != encode(action) {
        return Err("noncanonical wire action".into());
    }
    Ok(action)
}

#[derive(Deserialize)]
struct Setup {
    decks: [Vec<u8>; 3],
    nobles: Vec<u8>,
    seat: usize,
    seed: u64,
}

fn view(o: &Observation) -> Value {
    let (phase, source) = match o.phase {
        Phase::Main => ("main", None),
        Phase::Payment(Source::Market(i)) => ("pay_market", Some(i)),
        Phase::Payment(Source::Reserved(i)) => ("pay_reserve", Some(i)),
        Phase::Return => ("return", None),
        Phase::Noble => ("noble", None),
        Phase::Terminal => ("terminal", None),
    };
    json!({
        "bank":o.bank,"market":o.market,"remaining":o.remaining,"nobles":o.nobles,
        "turn":o.turns,"actor":o.current,"viewer":o.viewer,"phase":phase,"slot":source,
        "players":o.players[..2].iter().enumerate().map(|(seat,p)| json!({
            "tokens":p.tokens,"bonuses":p.bonuses,"score":p.score,"nobles":p.nobles,
            "owned":(0..90).filter(|i| p.owned & (1_u128 << i) != 0).collect::<Vec<_>>(),
            "reserved":p.reserved.iter().take(o.reserved_counts[seat] as usize)
                .map(|r| json!([r.card,r.tier,r.public])).collect::<Vec<_>>()
        })).collect::<Vec<_>>()
    })
}

struct Table {
    state: GameState,
    agent: NeuralAgent,
    seat: usize,
    opp_s: f64,
    simulations: u64,
    calls: u64,
}

impl Table {
    fn status(&self) -> Value {
        let actor = self.state.current_player();
        let mut legal = ActionSet::new();
        self.state.legal_actions(&mut legal);
        json!({
            "view":view(&self.state.observe(actor)), "legal":legal.iter().copied().map(encode).collect::<Vec<_>>(),
            "winner_mask":self.state.outcome().map(|outcome| outcome.winners),
            "opponent_seconds":self.opp_s,"simulations":self.simulations,"inferences":self.calls
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = Box::leak(Box::new(Model::from_bytes(&std::fs::read(
        args.next().ok_or("model")?,
    )?)));
    let budget = args.next().ok_or("simulations")?.parse::<u32>()?;
    let threads = args.next().ok_or("threads")?.parse::<usize>()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let mut tables = Vec::<Table>::new();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let req: Value = serde_json::from_str(&line?)?;
        let result = match req["op"].as_str().ok_or("expected op")? {
            "catalog" => json!({
                "cards":CARDS.iter().map(|c| (c.tier+1,c.bonus,c.points,c.cost)).collect::<Vec<_>>(),
                "nobles":NOBLES
            }),
            "start" => {
                let setups: Vec<Setup> = serde_json::from_value(req["games"].clone())?;
                tables.clear();
                for setup in setups {
                    let [a, b, c] = &setup.decks;
                    let state = GameState::new_benchmark_setup(2, [a, b, c], &setup.nobles)?;
                    let mut agent = NeuralAgent::new(
                        setup.seed,
                        SearchConfig {
                            iterations: budget,
                            depth: 64,
                            ..Default::default()
                        },
                    );
                    agent.transferred = true;
                    agent.external_model = Some(model);
                    agent.world_pool = 3;
                    agent.chance_universes = 3;
                    agent.dynamic_fpu = true;
                    agent.cpuct = 0.4;
                    agent.fpu_reduction = 0.02965;
                    agent.uniform_prior = 0.0;
                    tables.push(Table {
                        state,
                        agent,
                        seat: setup.seat,
                        opp_s: 0.0,
                        simulations: 0,
                        calls: 0,
                    });
                }
                json!(tables.iter().map(Table::status).collect::<Vec<_>>())
            }
            "step" => {
                let moves: Vec<Option<[u8; 7]>> = serde_json::from_value(req["moves"].clone())?;
                if moves.len() != tables.len() {
                    return Err("move count differs from table count".into());
                }
                let audit = req["audit"].as_bool().unwrap_or(false);
                let results: Vec<_> = tables.par_iter_mut().zip(moves).map(|(table, mv)| {
                    let actor = table.state.current_player();
                    let mut actions = ActionSet::new();
                    table.state.legal_actions(&mut actions);
                    if actions.is_empty() || table.state.turns() >= 124 {
                        if mv.is_some() { return Err("action sent to a finished table".to_string()); }
                        return Ok(json!({"status": table.status()}));
                    }
                    let action = if actor == table.seat {
                        decode(mv.ok_or("Arkenstone move missing")?)?
                    } else {
                        if mv.is_some() { return Err("move sent for SplendoRust".to_string()); }
                        let before = table.agent.work_counts();
                        let start = Instant::now();
                        let result = table.agent.select_action(&table.state.observe(actor), &actions);
                        table.opp_s += start.elapsed().as_secs_f64();
                        let after = table.agent.work_counts();
                        table.simulations += after.0 - before.0;
                        table.calls += after.1 - before.1;
                        result
                    };
                    table.state.apply_action(action).map_err(|e| e.to_string())?;
                    if audit { table.state.check_invariants().map_err(|e| e.to_string())?; }
                    Ok(json!({"move":encode(action),"status":table.status(),
                        "views":audit.then(|| [view(&table.state.observe(0)),view(&table.state.observe(1))])}))
                }).collect::<Result<_, String>>()?;
                json!(results)
            }
            _ => return Err("unknown operation".into()),
        };
        writeln!(out, "{result}")?;
        out.flush()?;
    }
    Ok(())
}
