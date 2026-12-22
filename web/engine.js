/* Scoring engine. Pure functions, no page code, so it can be tested alone.
   Mirrors the Python in propfinder/, and the tests check the two agree. */
(function (root) {
  'use strict';
  const LOG_STATS = 4;
  const PARTS = {
    PTS: [0], REB: [1], AST: [2], FG3M: [3], STL: [4], BLK: [5], TOV: [6],
    PRA: [0, 1, 2], PR: [0, 1], PA: [0, 2], RA: [1, 2], STOCKS: [4, 5],
  };
  const MIN_EXPECTED = 0.05, ONE_SIDED_MARGIN = 0.03, KEY_MINUTES = 20, REGULAR_MINUTES = 15;
  const HOUR = 36e5, SAME_GAME_HOURS = 6;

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

  /* The trained models give the number for the listed lineup. When someone is
     switched in or out, a simple model says how far that should move it. */
  function project(board, player, stat, out) {
    const now = projectSimple(board, player, stat, out);
    if (!player.learned) return { ...now, patterns: 0 };
    const listed = board.players.filter(p => p.team === player.team && listedOut(p));
    const before = projectSimple(board, player, stat, listed);
    const patterns = player.learned[stat][0] - before.mean;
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

  /* With several books in hand, their middle beats any single one. */
  function sharedMeans(board, means) {
    const m = board.market, here = new Set(board.games.map(g => g.id));
    for (const [game, pid, stat, , median, refs] of (m ? m.rows : [])) {
      if (here.has(game) && refs.length) means.set(pid + stat, { mean: median, spread: m.curves[stat] });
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
      const spread = ladder(board.models[stat]);
      means.set(key, { mean: solveMean(b.fair, spread, b.k), spread });
    }
    return sharedMeans(board, means);
  }

  /* Weigh our chance against the books' the way past results say to.
     `share` lets a person give our side more or less say. */
  const ownShare = w => w.mine / (w.mine + w.books);
  function weigh(w, stat, mine, books, share = ownShare(w)) {
    const lean = share * logit(mine) + (1 - share) * logit(books);
    return sigmoid(w.side + (w[stat] || 0) + (w.mine + w.books) * lean);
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
      const stats = tail(proj.mean, (p.learned && p.learned[stat][1]) || m.spread, k);
      const market = books.get(key);
      const fair = market ? tail(market.mean, market.spread, k) : null;
      const est = fair == null ? stats : weigh(board.weights, stat, stats, fair, opts.weight);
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

  /* A leg has a whole target `k`, or a PrizePicks `line` that can tie. */
  function settle(leg, results, names) {
    const game = results[leg.game];
    if (!game) return 'open';
    const row = game[leg.pid];
    if (!row) return 'void';
    const v = row[names.indexOf(leg.stat)];
    if (leg.line != null && v === leg.line) return 'void';
    const over = leg.line != null ? v > leg.line : v >= leg.k;
    return over === (leg.side === 'over') ? 'won' : 'lost';
  }

  /* ---- Best bets. The rule lives in propfinder/market.py. ---- */
  const WORTH_IT = 1.01, QUARTER = 0.25, MOST_AT_RISK = 0.01;

  const boosted = (odds, boost) => 1 + (odds - 1) * (1 + boost);

  /* Compare every price with the chance worked out for it. */
  function priceMarket(m, opts) {
    const tips = new Map(m.games.map(g => [g.id, new Date(g.tip).getTime()]));
    const boost = opts.boost || 0, out = [];
    for (const [i, v, line, over, under, chance] of m.prices) {
      const venue = m.venues[v], [game, pid, stat, mine, median, refs] = m.rows[i];
      const hours = (tips.get(game) - opts.now) / HOUR;
      const others = refs.filter(r => m.reference[r] !== venue[1]).length;
      if (hours <= 0 || others < m.rules.others || (opts.venues && !opts.venues.has(venue[0]))) continue;
      const k = Math.floor(line) + 1;
      for (const [side, raw, p] of [['over', over, chance], ['under', under, 1 - chance]]) {
        if (raw == null || raw < m.rules.odds[0] || raw > m.rules.odds[1]) continue;
        const odds = boosted(raw, boost);
        out.push({
          id: [game, pid, stat, line, side, venue[0]].join('|'), game, pid, stat, line, k, side,
          venue, raw, odds, chance: p, need: 1 / odds, value: p * odds - 1, mine, median, others, hours,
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
      if (players.has(p.pid) || (games[p.game] || 0) >= perGame) return false;
      players.add(p.pid); games[p.game] = (games[p.game] || 0) + 1;
      return true;
    });
  }

  /* The tested rule: prices that clear the value bar early enough. */
  const bestPicks = (m, opts) => spreadOut(priceMarket(m, opts).filter(p =>
    p.value >= m.rules.value && p.hours >= m.rules.cutoff[p.venue[2]]), m.rules.game);

  /* Where a profit boost is worth the most. */
  const boostPicks = (m, opts) => spreadOut(priceMarket(m, opts), Infinity);

  /* A quarter of the textbook stake, never more than 1% of the bankroll. */
  function stakeFor(pick, bankroll) {
    const share = Math.min(pick.value / (pick.odds - 1) * QUARTER, MOST_AT_RISK);
    return Math.max(1, Math.round(share * bankroll));
  }

  /* ---- PrizePicks slips. Mirrors propfinder/pickem.py. ---- */

  /* Rate a pick again when its line has moved: the better side, its chance,
     and whether it still clears the bar. Exact ties are left out. */
  function rateLine(rules, pick, line) {
    const [mean, spread] = pick.curve, [good, breakEven, strongest] = rules.bar;
    const above = tail(mean, spread, Math.floor(line) + 1);
    const below = 1 - tail(mean, spread, Math.ceil(line));
    const score = logit(below / (above + below)), w = rules.rule;
    const less = sigmoid(w.side + w.score * score + w[pick.stat] + w[`score ${pick.stat}`] * score);
    const raw = Math.max(less, 1 - less);
    const honest = sigmoid(rules.shown.one + rules.shown.score * logit(Math.min(raw, strongest)));
    const keep = raw >= good && honest >= breakEven;
    return { side: less >= 0.5 ? 'less' : 'more', raw, chance: keep ? honest : Math.min(raw, honest), keep };
  }

  /* Same simplification as clean_name in odds.py. */
  const cleanName = name => name.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase()
    .replace(/\b(jr|sr|ii|iii|iv)\b\.?/g, '').replace(/[^a-z]/g, '');

  /* The lines sent with the page: [player, stat, line, [more, less], time]. */
  const readOffers = rules => rules.offers.map(([player, stat, line, open, time]) =>
    ({ player, stat: rules.stats[stat], line, open, seen: rules.times[time] }));

  /* Lines from the daily copy of the board, matched by name and start time. */
  function readMirror(rules, payload) {
    const byName = new Map(), tips = new Map(rules.games.map(g => [g.id, +new Date(g.tip)])), out = [];
    rules.players.forEach((p, i) => {
      const name = cleanName(p.name);
      byName.set(name, [...(byName.get(name) || []), i]);
    });
    for (const row of payload.props || []) {
      const stat = rules.labels[row.stat], start = +new Date(row.startTimeIso);
      if (!stat || row.oddsType !== 'standard') continue;
      const player = (byName.get(cleanName(String(row.player || ''))) || [])
        .find(i => Math.abs(tips.get(rules.players[i].game) - start) <= SAME_GAME_HOURS * HOUR);
      if (player == null) continue;
      out.push({ player, stat, line: +row.line, open: [1, 1], seen: String(row.providerFetchedAt || payload.scrapedAt) });
    }
    return out;
  }

  /* Regulars whose status changed after the projections were made. */
  function lateNews(rules, payload) {
    const rows = (payload.injuries || []).flatMap(team => team.injuries || []);
    const out = new Set(rows.filter(listedOut).map(row => cleanName(row.athlete.displayName)));
    if (!out.size) return [];
    const changed = (list, now) => list
      .filter(p => p.minutes >= REGULAR_MINUTES && out.has(cleanName(p.name)) === now)
      .map(p => ({ name: p.name, team: p.team, out: now }));
    const news = [...changed(rules.players, true), ...changed(rules.absent, false)];
    return [...new Map(news.map(n => [n.name, n])).values()];
  }

  /* Keep the latest line for each player and stat. */
  function newestLines(...groups) {
    const best = new Map();
    for (const o of groups.flat()) {
      const key = o.player + o.stat, old = best.get(key);
      if (!old || new Date(o.seen) > new Date(old.seen)) best.set(key, o);
    }
    return [...best.values()];
  }

  /* Each player's best line, when it clears the bar. Mirrors rate() and
     choose(), so the page and the record agree. */
  function choosePicks(rules, offers) {
    const [most, perGame] = rules.limits, players = new Set(), games = {}, out = [];
    const rated = offers.map(o => {
      const p = rules.players[o.player], i = rules.stats.indexOf(o.stat), curve = p.curves[i];
      const mine = { ...o, game: p.game, pid: p.pid, name: p.name, team: p.team, curve, mean: curve[0], average: p.average[i], values: p.recent.map(g => g[i]) };
      return { ...mine, ...rateLine(rules, mine, o.line) };
    }).filter(x => x.open[x.side === 'more' ? 0 : 1]);
    rated.sort((a, b) => b.raw - a.raw || a.pid - b.pid || (a.stat < b.stat ? -1 : 1));
    for (const x of rated) {
      if (!x.keep || players.has(x.pid) || (games[x.game] || 0) >= perGame) continue;
      players.add(x.pid); games[x.game] = (games[x.game] || 0) + 1;
      out.push(x);
    }
    return out.slice(0, most);
  }

  /* Chance of exactly 0, 1, 2 and so on of the picks landing. */
  const hitCounts = chances => chances.reduce((spread, p) =>
    [...spread, 0].map((x, n) => x * (1 - p) + (n ? spread[n - 1] * p : 0)), [1]);

  /* What each number of hits pays, per $1. */
  function payTable(rules, kind, size) {
    if (kind === 'power') return rules.power[size] ? { [size]: rules.power[size] } : null;
    return rules.flex[size] || null;
  }

  /* Average return, chance of any payout, and a careful stake. */
  function rateSlip(chances, table, bankroll) {
    const spread = hitCounts(chances), pay = n => table[n] || 0;
    const back = spread.reduce((t, p, n) => t + p * pay(n), 0);
    const growth = f => spread.reduce((t, p, n) => t + p * Math.log(1 + f * (pay(n) - 1)), 0);
    let lo = 0, hi = 0.5;
    for (let i = 0; i < 40; i++) {
      const a = lo + (hi - lo) / 3, b = hi - (hi - lo) / 3;
      if (growth(a) < growth(b)) lo = a; else hi = b;
    }
    const share = Math.min(lo * QUARTER, MOST_AT_RISK);
    return {
      back, all: spread[chances.length],
      profit: spread.reduce((t, p, n) => t + (pay(n) > 1 ? p : 0), 0),
      stake: back > 1 ? Math.max(1, Math.round(share * bankroll)) : 0,
    };
  }

  /* The strongest picks for a slip: a game each while there are enough. */
  function fillSlip(picks, size) {
    for (let most = 1; most <= size; most++) {
      const games = {}, chosen = picks.filter(p => (games[p.game] = (games[p.game] || 0) + 1) <= most).slice(0, size);
      if (chosen.length === size) return chosen;
    }
    return picks.slice(0, size);
  }

  /* Total paid per $1, or null while a game is still to finish.
     A player who sits out, or an exact tie, drops the slip a size. */
  function settleSlip(bet, results, names) {
    const ends = bet.legs.map(l => settle(l, results, names));
    if (ends.includes('open')) return null;
    const live = ends.filter(x => x !== 'void'), won = live.filter(x => x === 'won').length;
    if (live.length < 2) return 1;
    const table = payTable(bet.pays, bet.kind, live.length) || payTable(bet.pays, 'power', live.length);
    return table[won] || 0;
  }

  const api = {
    priceMarket, bestPicks, boostPicks, stakeFor, boosted, listedOut, projectSimple, implied, decimal, american,
    tail, solveMean, weigh, ownShare, project, projectMinutes, score, splits, settle, value,
    rateLine, cleanName, readOffers, readMirror, lateNews, newestLines, choosePicks, hitCounts, payTable, rateSlip, fillSlip, settleSlip,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Engine = api;
})(typeof self !== 'undefined' ? self : this);
