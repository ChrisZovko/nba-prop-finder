/* Scoring engine. Pure functions, no page code, so it can be tested alone.
   Mirrors propfinder/model.py: tests/test_parity.py checks the two agree. */
(function (root) {
  'use strict';
  const LOG_STATS = 4;
  const PARTS = {
    PTS: [0], REB: [1], AST: [2], FG3M: [3], STL: [4], BLK: [5], TOV: [6],
    PRA: [0, 1, 2], PR: [0, 1], PA: [0, 2], RA: [1, 2], STOCKS: [4, 5],
  };
  const HIT_PRIOR = 15, MIN_EXPECTED = 0.05, ONE_SIDED_MARGIN = 0.03, KEY_MINUTES = 20;
  /* Disagreements this large usually mean news the stats have not seen. */
  const TRUST_LIMIT = 0.25;

  const implied = a => (a > 0 ? 100 / (a + 100) : -a / (-a + 100));
  const decimal = a => (a > 0 ? 1 + a / 100 : 1 + 100 / -a);
  const american = d => (d >= 2 ? Math.round((d - 1) * 100) : Math.round(-100 / (d - 1)));
  const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const logit = p => { const q = clip(p, 0.003, 0.997); return Math.log(q / (1 - q)); };
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  /* Chance of reaching at least k, from an expected value and a spread. */
  function tail(mean, spread, k) {
    if (k <= 0) return 1;
    let p, below = 0;
    if (spread <= 1.02) {
      p = Math.exp(-mean);
      for (let i = 0; i < k; i++) { below += p; p *= mean / (i + 1); }
    } else {
      const r = mean / (spread - 1), q = 1 - 1 / spread;
      p = Math.pow(1 / spread, r);
      for (let i = 0; i < k; i++) { below += p; p *= q * (r + i) / (i + 1); }
    }
    return clip(1 - below, 0, 1);
  }

  /* Expected value whose curve gives `chance` at k. */
  function solveMean(chance, spread, k) {
    let lo = 0.01, hi = 90;
    for (let i = 0; i < 50; i++) {
      const mid = (lo + hi) / 2;
      if (tail(mid, spread, k) < chance) lo = mid; else hi = mid;
    }
    return (lo + hi) / 2;
  }

  const value = (game, stat) => PARTS[stat].reduce((t, i) => t + game[LOG_STATS + i], 0);

  function modelChance(m, mean, k, hits, games) {
    const c = tail(mean, m.spread, k);
    const steady = (hits + HIT_PRIOR * c) / (games + HIT_PRIOR);
    return sigmoid(m.curve * logit(c) + m.history * logit(steady) + m.offset);
  }

  /* Output missing tonight beyond what this player is used to. */
  function missing(player, stat, stats, out) {
    const i = stats.indexOf(stat);
    let total = 0;
    for (const mate of out) if (mate.id !== player.id && mate.regular) total += mate.avg[i];
    return total - player.usual[i];
  }

  /* Tonight's minutes: habit plus a share of what absent teammates leave. */
  function projectMinutes(board, player, out) {
    const w = board.models.MIN.weights;
    let all = -player.usualMin[0], same = -player.usualMin[1];
    for (const mate of out) if (mate.id !== player.id && mate.regular) {
      all += mate.min;
      if (mate.group === player.group) same += mate.min;
    }
    const extra = w[3] * same + w[4] * all + player.room * (w[5] * same + w[6] * all);
    return clip(player.minHabit + extra, 1, 44);
  }

  const listedOut = p => /^(out|doubtful)$/i.test(p.status);

  /* Trees give the number for the listed lineup. When someone is switched in
     or out, the simple model says how far that change should move it. */
  function project(board, player, stat, out) {
    const now = projectSimple(board, player, stat, out);
    if (!player.learned) return { ...now, patterns: 0 };
    const listed = board.players.filter(p => p.team === player.team && listedOut(p));
    const before = projectSimple(board, player, stat, listed);
    const patterns = player.learned[stat] - before.mean;
    return { ...now, patterns, mean: Math.max(MIN_EXPECTED, now.mean + patterns) };
  }

  function projectSimple(board, player, stat, out) {
    const m = board.models[stat], gap = missing(player, stat, board.stats, out);
    const [base, form, perMinutes, opponent, home, tired] = player.parts[stat];
    const mins = projectMinutes(board, player, out);
    const minutes = perMinutes * (mins / player.min - 1);
    const mates = m.weights[3] * gap;
    const mean = Math.max(MIN_EXPECTED, base + form + minutes + opponent + home + tired + mates);
    return { mean, mins, base, form, minutes, opponent, home, tired, mates };
  }

  /* The spread measured from the book's own ladder, when there was one. */
  const ladder = m => m.book_spread || m.spread;

  /* With several books in hand, their shared number beats any single one. */
  function sharedMeans(board, means) {
    const m = board.market, here = new Set(board.games.map(g => g.id));
    for (const [game, pid, stat, mean, , refs] of (m ? m.rows : [])) {
      if (!here.has(game) || refs.length < m.rules.others) continue;
      const k = Math.max(1, Math.round(mean)), fair = tail(mean, m.curves[stat], k);
      means.set(pid + stat, { mean: solveMean(fair, ladder(board.models[stat]), k), k, fair, two: true });
    }
    return means;
  }

  /* The book's own expected value, read from its most balanced price. */
  function bookMeans(board, lines) {
    const best = new Map();
    for (const [pid, stat, k, over, under] of lines) {
      if (over == null) continue;
      const o = implied(over);
      const fair = under == null ? o - ONE_SIDED_MARGIN : o / (o + implied(under));
      if (fair <= 0.02) continue;
      const key = pid + stat, rank = (under == null ? 1 : 0) + Math.abs(fair - 0.5);
      const seen = best.get(key);
      if (!seen || rank < seen.rank) best.set(key, { rank, fair, k, two: under != null });
    }
    const means = new Map();
    for (const [key, b] of best) {
      const stat = key.replace(/^\d+/, '');
      const mean = solveMean(b.fair, ladder(board.models[stat]), b.k);
      means.set(key, { mean, k: b.k, fair: b.fair, two: b.two });
    }
    return sharedMeans(board, means);
  }

  /* Start at the book's number and lean toward the stats, less so when far apart. */
  function blend(stats, fair, weight) {
    const w = weight * Math.max(0, 1 - Math.abs(stats - fair) / TRUST_LIMIT);
    return sigmoid(w * logit(stats) + (1 - w) * logit(fair));
  }

  /* Score every price. `weight` is how much the stats move the book's number. */
  function score(board, opts) {
    const byId = new Map(board.players.map(p => [p.id, p]));
    const outByTeam = {};
    for (const p of board.players) if (opts.isOut(p)) (outByTeam[p.team] ||= []).push(p);
    const lines = board.lines.map(l => l);
    const books = bookMeans(board, lines), cache = new Map(), rows = new Map();
    for (const [pid, stat, k, over, under, book] of lines) {
      const p = byId.get(pid);
      if (!p || opts.isOut(p)) continue;
      const key = pid + stat;
      if (!cache.has(key)) {
        cache.set(key, {
          proj: project(board, p, stat, outByTeam[p.team] || []),
          values: p.log.map(g => value(g, stat)),
        });
      }
      const { proj, values } = cache.get(key), m = board.models[stat];
      const hits = values.filter(v => v >= k).length, n = values.length;
      const stats = modelChance(m, proj.mean, k, hits, n);
      const market = books.get(key);
      const fair = market ? tail(market.mean, ladder(m), k) : null;
      const est = fair == null ? stats : blend(stats, fair, opts.weight);
      for (const [side, price] of [['over', over], ['under', under]]) {
        if (price == null) continue;
        const flip = x => (side === 'over' ? x : 1 - x);
        const id = [pid, stat, k, side].join('|');
        const need = implied(price), chance = flip(est);
        const row = {
          id, p, stat, k, side, price, book, need, chance, gap: chance - need,
          stats: flip(stats), fair: fair == null ? null : flip(fair),
          hits: side === 'over' ? hits : n - hits, n, proj, values,
          alt: under == null, value: chance * decimal(price) - 1,
        };
        const seen = rows.get(id);
        if (!seen || decimal(price) > decimal(seen.price)) rows.set(id, row);
      }
    }
    return [...rows.values()];
  }

  /* Hit rate in games a teammate missed, for tonight's absences only. */
  function splits(row, out) {
    return out.filter(m => m.min >= KEY_MINUTES && row.p.without[m.id]).map(m => {
      const idx = row.p.without[m.id], clears = v => (row.side === 'over' ? v >= row.k : v < row.k);
      return {
        mate: m, games: idx.length, hits: idx.filter(i => clears(row.values[i])).length,
        mean: idx.reduce((t, i) => t + row.values[i], 0) / idx.length, idx,
      };
    }).filter(s => s.games < row.n).sort((a, b) => b.mate.min - a.mate.min);
  }

  function settle(leg, results) {
    const game = results[leg.game];
    if (!game) return 'open';
    const line = game[leg.pid];
    if (!line) return 'void';
    const v = line[leg.statIndex];
    return (leg.side === 'over' ? v >= leg.k : v < leg.k) ? 'won' : 'lost';
  }

  /* ---- Best bets. Mirrors propfinder/market.py, and a test checks it. ---- */
  const HOUR = 36e5, WORTH_IT = 1.01, QUARTER = 0.25, MOST_AT_RISK = 0.01;

  const boosted = (odds, boost) => 1 + (odds - 1) * (1 + boost);

  /* Compare every price with the market's shared number. */
  function priceMarket(m, opts) {
    const tips = new Map(m.games.map(g => [g.id, new Date(g.tip).getTime()]));
    const boost = opts.boost || 0, out = [];
    for (const [i, v, line, over, under] of m.prices) {
      const venue = m.venues[v], [game, pid, stat, mean, median, refs] = m.rows[i];
      const hours = (tips.get(game) - opts.now) / HOUR;
      const others = refs.filter(r => m.reference[r] !== venue[1]).length;
      if (hours <= 0 || others < m.rules.others || (opts.venues && !opts.venues.has(venue[0]))) continue;
      const k = Math.floor(line) + 1, chance = tail(mean, m.curves[stat], k);
      for (const [side, raw, p] of [['over', over, chance], ['under', under, 1 - chance]]) {
        if (raw == null || raw < m.rules.odds[0] || raw > m.rules.odds[1]) continue;
        const odds = boosted(raw, boost);
        out.push({
          id: [game, pid, stat, line, side, venue[0]].join('|'), game, pid, stat, line, k, side,
          venue, raw, odds, chance: p, need: 1 / odds, value: p * odds - 1, median, others, hours,
          /* The worst listed price that still leaves a 1% edge. */
          floor: 1 + (WORTH_IT / p - 1) / (1 + boost),
        });
      }
    }
    return out.sort((a, b) => b.value - a.value || a.pid - b.pid || (a.venue[0] < b.venue[0] ? -1 : 1));
  }

  /* One per player, and only so many per game. */
  function spreadOut(picks, perGame) {
    const players = new Set(), games = {};
    return picks.filter(p => {
      const who = p.game + '|' + p.pid;
      if (players.has(who) || (games[p.game] || 0) >= perGame) return false;
      players.add(who); games[p.game] = (games[p.game] || 0) + 1;
      return true;
    });
  }

  /* The tested rule: game-day unders that clear the value bar early enough. */
  function bestPicks(m, opts) {
    const side = opts.side || 'under';
    return spreadOut(priceMarket(m, opts).filter(p =>
      p.side === side && p.value >= m.rules.value && p.hours >= m.rules.cutoff[p.venue[2]] && p.hours < m.rules.night), m.rules.game);
  }

  /* Where a profit boost is worth the most, over or under. */
  const boostPicks = (m, opts) => spreadOut(priceMarket(m, opts), Infinity);

  /* A quarter of the textbook stake, never more than 1% of the bankroll. */
  function stakeFor(pick, bankroll) {
    const share = Math.min(pick.value / (pick.odds - 1) * QUARTER, MOST_AT_RISK);
    return Math.max(1, Math.round(share * bankroll));
  }

  const api = { priceMarket, bestPicks, boostPicks, stakeFor, boosted, listedOut, projectSimple, implied, decimal, american, tail, solveMean, modelChance, blend, project, projectMinutes, score, splits, settle, value };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Engine = api;
})(typeof self !== 'undefined' ? self : this);
