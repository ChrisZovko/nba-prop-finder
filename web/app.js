/* Page code. The math is in engine.js, and the test results it quotes are in proof.js. */
(()=>{
const $=i=>document.getElementById(i),E=Engine;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const NAMES={PTS:'points',REB:'rebounds',AST:'assists',FG3M:'threes',STL:'steals',BLK:'blocks',TOV:'turnovers',PRA:'pts + reb + ast',PR:'pts + reb',PA:'pts + ast',RA:'reb + ast',STOCKS:'steals + blocks',FGA:'shots attempted',FGM:'shots made',FG3A:'threes attempted',FTA:'free throws attempted',FTM:'free throws made',FG2A:'twos attempted',FG2M:'twos made',OREB:'offensive rebounds',DREB:'defensive rebounds',PF:'fouls'};
const APP_NAMES={FGA:'FG Attempted',FGM:'FG Made',FG3A:'3-PT Attempted',FG3M:'3-PT Made',FTA:'Free Throws Attempted',FTM:'Free Throws Made',FG2A:'Two Pointers Attempted',FG2M:'Two Pointers Made',PF:'Personal Fouls',BLK:'Blocked Shots'};
const PRESETS={best:{sort:'gap',kind:'all',side:'all',chance:0,rate:0,gap:-10,lo:-400,hi:200,n:15},likely:{sort:'chance',kind:'all',side:'all',chance:70,rate:70,gap:-10,lo:-1000,hi:200,n:15},alts:{sort:'gap',kind:'alt',side:'all',chance:0,rate:0,gap:-10,lo:-1000,hi:300,n:15},long:{sort:'gap',kind:'all',side:'over',chance:0,rate:0,gap:-10,lo:200,hi:3000,n:15}};
const PAGE=30;
const fresh=()=>({...PRESETS.best,preset:'best',text:'',game:'all',stats:[],weight:B?Math.round(E.ownShare(B.weights)*100):50,started:true});
let B,byId,store;
const S={f:fresh(),flips:{},prices:{},slip:[],bets:[],show:PAGE,tab:'slips',rows:[],stake:10,payout:'',mine:null,boost:0,bank:500,picks:[],setup:false,legs:null,kind:'flex',more:12,moved:{},offers:[],list:[],touched:false,pays:{},news:[],checkedAt:0};
const BOOSTS=[0,10,20,25,30,33,40,50,100];
const local={get(k,d){try{return JSON.parse(localStorage.getItem('pf-'+k))??d}catch{return d}},set(k,v){try{localStorage.setItem('pf-'+k,JSON.stringify(v))}catch{}}};
const pct=x=>Math.round(x*100)+'%',pts=x=>{const v=(x*100).toFixed(1).replace(/^-0\.0$/,'0.0');return(+v>0?'+':'')+v},odd=a=>(a>0?'+':'')+a,money=x=>(x<0?'-$':'$')+Math.abs(x).toFixed(2);
const parseOdds=t=>{const v=parseInt(String(t).replace(/[^\d-]/g,''),10);return Math.abs(v)>=100?v:null};
const pick=r=>r.side==='over'?`${r.k}+ ${NAMES[r.stat]}`:`Under ${r.k-.5} ${NAMES[r.stat]}`;
const isOut=p=>S.flips[p.id]??E.listedOut(p);
const outFor=team=>B.players.filter(p=>p.team===team&&p.regular&&isOut(p));
const gameOf=id=>B.games.find(g=>g.id===id);
const clock=g=>new Date(g.tip).toLocaleTimeString('en-US',{hour:'numeric',minute:'2-digit',timeZone:'America/New_York'})+' ET';
const started=g=>Date.now()>=new Date(g.tip).getTime();
const last=p=>p.name.split(' ').slice(1).join(' ')||p.name;
function toast(t){$('toast').textContent=t;$('toast').hidden=false;clearTimeout(toast.t);toast.t=setTimeout(()=>$('toast').hidden=true,2600)}

function rescore(){
  S.rows=E.score(B,{weight:S.f.weight/100,isOut});
  for(const r of S.rows){const mine=S.prices[r.id];if(mine){r.price=mine;r.mine=true;r.need=E.implied(mine);r.gap=r.chance-r.need;r.value=r.chance*E.decimal(mine)-1}}
}
function visible(){
  const f=S.f,q=f.text.trim().toLowerCase(),hide=f.started&&B.games.some(g=>!started(g)),lo=E.decimal(f.lo),hi=E.decimal(f.hi);
  const key={gap:r=>r.gap,chance:r=>r.chance,rate:r=>r.hits/r.n,value:r=>r.value}[f.sort];
  return S.rows.filter(r=>(!q||r.p.name.toLowerCase().includes(q))&&(f.game==='all'||r.p.game==f.game)&&(!f.stats.length||f.stats.includes(r.stat))&&(f.kind==='all'||(f.kind==='alt')===r.alt)&&(f.side==='all'||r.side===f.side)&&r.n>=f.n&&r.chance*100>=f.chance&&r.hits/r.n*100>=f.rate&&(f.gap<=-10||r.gap*100>=f.gap)&&E.decimal(r.price)>=lo-1e-9&&E.decimal(r.price)<=hi+1e-9&&!(hide&&started(gameOf(r.p.game)))).sort((a,b)=>key(b)-key(a));
}
const far=r=>r.fair!=null&&Math.abs(r.stats-r.fair)>.15;
function bars(r,big){
  const v=r.values,top=Math.max(r.k*1.25,...v,1),sp=big?E.splits(r,outFor(r.p.team))[0]:null;
  return `<div class="games" role="img" aria-label="Season game by game: cleared ${r.hits} of ${r.n}">${v.map((x,i)=>{const hit=r.side==='over'?x>=r.k:x<r.k,g=r.p.log[i];return `<i class="${hit?'hit':''}" style="height:${Math.max(3,x/top*100)}%${sp&&!sp.idx.includes(i)?';opacity:.4':''}" title="${g[0]} vs ${esc(g[1])}: ${x}"></i>`}).join('')}<u style="bottom:${(r.k-.5)/top*100}%"></u></div>`;
}
function reasons(r){
  const j=r.proj,n=NAMES[r.stat],out=outFor(r.p.team).filter(m=>m.id!==r.p.id),i=B.stats.indexOf(r.stat),opp=r.p.oppFactor[i]-1,sg=x=>(x>0?'+':'')+x.toFixed(1),list=[];
  const add=(x,t)=>{if(Math.abs(x)>=.1)list.push([Math.abs(x),t])};
  add(j.form,`Recent form: ${sg(j.form)} ${n}`);
  add(j.minutes,`Projected ${Math.round(j.mins)} minutes against a ${Math.round(r.p.min)} average: ${sg(j.minutes)} ${n}`);
  add(j.mates,j.mates>0?`${out.slice(0,3).map(last).join(', ')||'Teammates'} out, so more to go around: ${sg(j.mates)} ${n}`:`Team is healthier than in most of his games: ${sg(j.mates)} ${n}`);
  add(j.opponent,`${r.p.opp} allows ${Math.abs(opp*100).toFixed(0)}% ${opp>0?'more':'fewer'} ${n} than average: ${sg(j.opponent)}`);
  add(j.patterns,`Other patterns the trained model picked up: ${sg(j.patterns)} ${n}`);
  add(j.tired,`Second night of a back-to-back: ${sg(j.tired)} ${n}`);
  return list.sort((a,b)=>b[0]-a[0]).map(x=>x[1]);
}
function oneLine(r){
  if(far(r))return `<span class="warn">Stats and book disagree by a lot. Check the news.</span>`;
  const s=E.splits(r,outFor(r.p.team)).find(s=>s.games>=3);
  if(s)return `${esc(last(s.mate))} is out: cleared ${s.hits} of ${s.games} without him`;
  return esc(reasons(r)[0]||`Averages ${(r.values.reduce((a,b)=>a+b,0)/r.n).toFixed(1)} ${NAMES[r.stat]}`);
}
const inSlip=r=>S.slip.includes(r.id);
function card(r){
  const g=gameOf(r.p.game),l10=r.values.slice(-10).filter(v=>r.side==='over'?v>=r.k:v<r.k).length,q=/question|day/i.test(r.p.status)&&S.flips[r.p.id]===undefined;
  return `<article class="card"><div class="top"><div><div class="pick">${esc(pick(r))}</div><div><b>${esc(r.p.name)}</b>${q?' <small>(questionable)</small>':''}</div><small>${esc(r.p.team)} ${r.p.home?'vs':'at'} ${esc(r.p.opp)}, ${clock(g)}</small></div><div style="text-align:right"><div class="price">${odd(r.price)}</div><small>${r.mine?'your price':r.alt?'alternate':'main line'}</small></div></div>
<div><div class="meter"><i style="width:${r.chance*100}%"></i><b style="left:${r.need*100}%"></b></div><div class="meta" style="margin-top:7px"><span><b>${pct(r.chance)}</b> chance</span><span>needs ${pct(r.need)}</span><span class="gap ${r.gap>0?'up':''}">${pts(r.gap)} gap</span></div></div>
${bars(r)}<div class="meta"><span>Season <b>${r.hits} of ${r.n}</b></span><span>Last 10: <b>${l10}</b></span></div><p class="s">${oneLine(r)}</p>
<div class="row"><button data-open="${r.id}">Details</button><button data-slip="${r.id}" aria-pressed="${inSlip(r)}">${inSlip(r)?'In parlay':'+ Parlay'}</button><button class="main" data-track="${r.id}">Track</button></div></article>`;
}
function drawBoard(){
  const list=visible(),pos=list.filter(r=>r.gap>0).length;
  $('cards').innerHTML=list.slice(0,S.show).map(card).join('')||'<p class="note">Nothing matches. Loosen a filter, or reset them.</p>';
  $('summary').textContent=`${list.length.toLocaleString()} prices shown. ${pos} beat break-even by our estimate.`;
  $('more').hidden=list.length<=S.show;
  for(const b of document.querySelectorAll('[data-preset]'))b.setAttribute('aria-pressed',S.f.preset===b.dataset.preset);
}
function syncFilters(){
  const f=S.f;for(const k of['text','game','sort','kind','side','n','chance','rate','gap','weight'])$('f-'+k).value=f[k];
  $('f-lo').value=odd(f.lo);$('f-hi').value=odd(f.hi);$('f-started').checked=f.started;labels();
  for(const b of $('f-stats').children)b.setAttribute('aria-pressed',f.stats.includes(b.dataset.stat));
}
function labels(){const f=S.f;$('o-chance').textContent=f.chance+'%';$('o-rate').textContent=f.rate+'%';$('o-gap').textContent=f.gap<=-10?'any':(f.gap>0?'+':'')+f.gap;$('o-weight').textContent=f.weight+'%'}
const find=id=>S.rows.find(r=>r.id===id);

function openSheet(id){
  const r=find(id);if(!r)return;S.sheet=id;
  const sp=E.splits(r,outFor(r.p.team)),ladder=S.rows.filter(x=>x.p.id===r.p.id&&x.stat===r.stat&&x.side===r.side).sort((a,b)=>a.k-b.k);
  $('sheetbody').innerHTML=`<div class="top"><div><h2>${esc(r.p.name)}</h2><p>${esc(pick(r))}, ${esc(r.p.team)} ${r.p.home?'vs':'at'} ${esc(r.p.opp)}</p></div><button data-close>Close</button></div>
<div class="stats"><div><div class="big">${pct(r.chance)}</div><small>our chance</small></div><div><div class="big">${pct(r.need)}</div><small>needed at ${odd(r.price)}</small></div><div><div class="big ${r.gap>0?'up':''}">${pts(r.gap)}</div><small>gap in points</small></div></div>
<p class="s">Our model alone says ${pct(r.stats)}.${r.fair==null?'':` ${B.market?'The books together say':"The book's own fair number is"} about ${pct(r.fair)}.`} Fair price at our chance: ${odd(E.american(1/r.chance))}.</p>
${far(r)?'<p class="note warn">The stats and the book are far apart. That usually means a role change or news the stats have not caught up with. Check before you bet.</p>':''}
<label>Price in your app<div class="row"><input id="myprice" style="flex:2" inputmode="text" value="${odd(r.price)}"><button data-setprice="${r.id}">Update</button></div></label>
<div><h3>Why</h3><p style="margin:8px 0">Stats project ${r.proj.mean.toFixed(1)} ${NAMES[r.stat]}. Season average is ${(r.values.reduce((a,b)=>a+b,0)/r.n).toFixed(1)}.</p><ul>${reasons(r).map(t=>`<li>${esc(t)}</li>`).join('')||'<li>Nothing unusual about tonight.</li>'}</ul></div>
<div><h3>Every game this season</h3><p class="s" style="margin:6px 0 10px">Red cleared the line. Oldest on the left.${sp[0]?` Bright bars are games without ${esc(last(sp[0].mate))}.`:''}</p>${bars(r,true)}</div>
${sp.length?`<div><h3>Without tonight's missing teammates</h3>${sp.map(s=>`<div class="leg"><span>${esc(s.mate.name)}</span><span><b>${s.hits} of ${s.games}</b> <small>avg ${s.mean.toFixed(1)}</small></span></div>`).join('')}<p class="s" style="margin-top:8px">Small samples. Read these as clues.</p></div>`:''}
<div><h3>All ${NAMES[r.stat]} lines, ${r.side}</h3><table><thead><tr><th>Line</th><th>Price</th><th>Chance</th><th>Needs</th><th>Gap</th></tr></thead><tbody>${ladder.map(x=>`<tr class="${x.id===r.id?'on':''}"><td>${x.side==='over'?x.k+'+':'U '+(x.k-.5)}</td><td>${odd(x.price)}</td><td>${pct(x.chance)}</td><td>${pct(x.need)}</td><td class="${x.gap>0?'up':''}">${pts(x.gap)}</td></tr>`).join('')}</tbody></table></div>
<div class="row"><button data-slip="${r.id}" aria-pressed="${inSlip(r)}">${inSlip(r)?'Remove from parlay':'Add to parlay'}</button><button class="main" data-track="${r.id}">Track this bet</button></div>`;
  if(!$('sheet').open)$('sheet').showModal();
}
function drawParlay(){
  const legs=S.slip.map(find).filter(Boolean);S.slip=legs.map(r=>r.id);$('pcount').textContent=legs.length?` (${legs.length})`:'';
  if(!legs.length){$('parlay').innerHTML='<div class="top"><h2>Parlay</h2><button data-tab="board">Back</button></div><p class="note">No legs yet. Tap "+ Parlay" on any line, and the combined chance and payout show up here.</p>';return}
  const chance=legs.reduce((t,r)=>t*r.chance,1),dec=legs.reduce((t,r)=>t*E.decimal(r.price),1),own=parseOdds(S.payout),d=own?E.decimal(own):dec,need=1/d,games=legs.map(r=>r.p.game),same=new Set(games).size<games.length;
  $('parlay').innerHTML=`<div class="top"><h2>Parlay, ${legs.length} ${legs.length===1?'leg':'legs'}</h2><button data-tab="board">Back</button></div><div>${legs.map(r=>`<div class="leg"><div><b>${esc(r.p.name)}</b><br>${esc(pick(r))} <small>${odd(r.price)}, ${pct(r.chance)} chance</small></div><button data-slip="${r.id}">Remove</button></div>`).join('')}</div>
<div class="stats"><div><div class="big">${(chance*100).toFixed(chance<.1?1:0)}%</div><small>all legs hit</small></div><div><div class="big">${(need*100).toFixed(need<.1?1:0)}%</div><small>needed to break even</small></div><div><div class="big">${odd(E.american(d))}</div><small>${own?'your price':'combined price'}</small></div></div>
${same?'<p class="note warn">Some legs share a game, so they affect each other. The combined chance here treats them as separate, and your app will price a same-game parlay its own way. Enter that price below.</p>':''}
<div class="grid"><label>Stake in dollars<input id="stake" type="number" min="0" step="1" inputmode="decimal" value="${S.stake}"></label><label>Parlay price in your app<input id="payout" inputmode="text" placeholder="${odd(E.american(dec))}" value="${esc(S.payout)}"></label></div>
<p class="s">Every leg has to be in the same app. Type that app's price above.</p><p>A win pays <b>${money(S.stake*(d-1))}</b> profit. On average this returns <b>${money(chance*d-1)}</b> per $1 staked.</p><div class="row"><button data-clear>Clear</button><button class="main" data-trackparlay>Track this parlay</button></div>`;
}
function drawLineups(){
  $('injnote').textContent=B.injuryNote;
  const teams=B.games.flatMap(g=>[[g.away,g],[g.home,g]]);
  $('teams').innerHTML=teams.map(([t,g])=>`<div class="team"><h3>${esc(t)}</h3><small>${esc(g.away)} at ${esc(g.home)}, ${clock(g)}</small>${B.players.filter(p=>p.team===t&&p.regular).sort((a,b)=>b.min-a.min).map(p=>{const o=isOut(p);return `<div class="leg"><span>${esc(p.name)}<br><small>${Math.round(p.min)} min, ${p.avg[0].toFixed(1)} pts${p.status&&S.flips[p.id]===undefined?', '+esc(p.status.toLowerCase()):''}</small></span><button data-flip="${p.id}" aria-pressed="${o}">${o?'Out':'In'}</button></div>`}).join('')}</div>`).join('');
}
function status(b){
  if(b.status&&b.status!=='open')return b.status;
  if(b.kind){const x=paid(b);return x==null?'open':x>b.stake?'won':x<b.stake?'lost':'void'}
  const r=b.legs.map(l=>E.settle(l,B.results,B.resultStats));
  if(r.includes('lost'))return 'lost';
  if(r.every(x=>x==='won'))return 'won';
  return r.length===1&&r[0]==='void'?'void':'open';
}
/* What a PrizePicks slip paid back in dollars, typed in or worked out. */
function paid(b){if(b.paid!=null)return b.paid;const x=E.settleSlip(b,B.results,B.resultStats);return x==null?null:x*b.stake}
const profit=(b,s)=>b.kind?(paid(b)==null?0:paid(b)-b.stake):s==='won'?b.stake*(E.decimal(b.price)-1):s==='lost'?-b.stake:0;
const legText=l=>l.line!=null?`${l.side==='over'?'More':'Less'} than ${l.line} ${NAMES[l.stat]}`:l.side==='over'?l.k+'+ '+NAMES[l.stat]:'Under '+(l.k-.5)+' '+NAMES[l.stat];
function betCard(b,s){
  const id=esc(b.id),mark={won:'✓',lost:'✗',void:'–',open:''},back=b.kind?paid(b):null;
  const legs=b.legs.map(l=>`<div>${b.kind?`<b>${mark[E.settle(l,B.results,B.resultStats)]}</b> `:''}<b>${esc(l.name)}</b> ${esc(legText(l))}</div>`).join('');
  const head=b.kind?`<div class="price">${back==null?'Open':money(back)}</div><small>${back==null?`${money(b.stake)} stake`:`back on ${money(b.stake)}`}</small>`:`<div class="price">${odd(b.price)}</div><small>${money(b.stake)} stake</small>`;
  const result=b.kind?`<label>Paid back in dollars<input data-paid="${id}" id="r-${id}" type="number" min="0" step="0.01" inputmode="decimal" value="${back==null?'':back.toFixed(2)}" placeholder="fills in after the games"></label>`:`<label>Result<select data-result="${id}" id="r-${id}">${['open','won','lost','void'].map(x=>`<option ${x===s?'selected':''}>${x}</option>`).join('')}</select></label>`;
  return `<div class="card"><div class="top"><div>${legs}<small>${b.kind?`PrizePicks, ${b.legs.length}-pick ${b.kind==='flex'?'Flex':'Power'}, `:''}${esc(b.date)}${b.kind?'':`, estimated ${pct(b.chance)}`}</small></div><div class="side">${head}</div></div><div class="grid">${result}<label>Stake<input data-stake="${id}" id="s-${id}" type="number" min="0" inputmode="decimal" value="${b.stake}"></label></div><button data-delete="${id}">Delete</button></div>`;
}
function drawBets(){
  const all=[...S.bets].sort((a,b)=>b.at-a.at).map(b=>[b,status(b)]),done=all.filter(x=>x[1]==='won'||x[1]==='lost'),won=done.filter(x=>x[1]==='won').length,net=all.reduce((t,[b,s])=>t+profit(b,s),0),risk=done.reduce((t,[b])=>t+b.stake,0);
  $('bets').innerHTML=`<h2>My bets</h2><div class="stats"><div><div class="big">${won}-${done.length-won}</div><small>won and lost</small></div><div><div class="big ${net>0?'up':''}">${money(net)}</div><small>profit</small></div><div><div class="big">${risk?Math.round(net/risk*100)+'%':'0%'}</div><small>return on stake</small></div></div><p class="s">${store.note}</p>`+(all.map(x=>betCard(...x)).join('')||'<p class="note">Nothing tracked yet. Tap "Track" on a slip or a line. Results fill in on their own after the games.</p>');
}
function trackSlip(){
  const legs=slipLegs(),r=slipRating(),stake=Math.max(1,+$('slipstake').value||r.stake||1);
  const b={id:Date.now().toString(36)+Math.random().toString(36).slice(2,6),at:Date.now(),date:B.date,stake,kind:S.kind,pays:paysNow(legs.length),chance:+r.all.toFixed(4),status:'open',legs:legs.map(x=>({pid:x.pid,name:x.name,game:x.game,stat:x.stat,line:x.line,side:x.side==='more'?'over':'under'}))};
  store.save(b).then(()=>{toast('Slip added to My bets');fill();drawSlips()}).catch(()=>toast('Could not save that slip. Try again.'));
}
function track(legs,price,chance){
  const b={id:Date.now().toString(36)+Math.random().toString(36).slice(2,6),at:Date.now(),date:B.date,stake:+S.stake||10,price,chance:+chance.toFixed(4),status:'open',legs:legs.map(r=>({pid:r.p.id,name:r.p.name,game:r.p.game,stat:r.stat,k:r.k,side:r.side}))};
  store.save(b).then(()=>toast('Added to My bets')).catch(()=>toast('Could not save that bet. Try again.'));
}
/* ---------------- PrizePicks ---------------- */
const etDay=t=>new Date(t).toLocaleDateString('en-CA',{timeZone:'America/New_York'});
const etTime=t=>new Date(t).toLocaleString('en-US',{weekday:'long',hour:'numeric',minute:'2-digit',timeZone:'America/New_York'})+' ET';
const etHour=t=>+new Date(t).toLocaleString('en-US',{hour:'2-digit',hourCycle:'h23',timeZone:'America/New_York'});
const newest=list=>list.reduce((t,x)=>Math.max(t,+new Date(x.seen)),0);
function setOffers(list){S.offers=list;S.list=E.choosePicks(P(),list);if(!S.touched)S.legs=null}
/* The daily copy lands around 7 AM. Read it here if our own update has not. */
async function freshLines(){
  const last=newest(S.offers);if(etDay(last)===etDay(Date.now())&&etHour(last)>=7)return;
  try{const r=await fetch(P().mirror,{cache:'no-cache'});if(!r.ok)return;
    const found=E.readMirror(P(),await r.json());if(newest(found)<=last)return;
    setOffers(E.newestLines(S.offers,found));header();if(S.tab==='slips')drawSlips();
  }catch(e){console.warn('No newer lines',e)}
}
/* Compare the injury list right now with the one our numbers used. */
async function freshNews(){
  try{const r=await fetch(P().news,{cache:'no-cache'});if(!r.ok)return;
    S.news=E.lateNews(P(),await r.json());S.checkedAt=Date.now();if(S.news.length&&!S.touched)S.legs=null;if(S.tab==='slips')drawSlips();
  }catch(e){console.warn('No injury news',e)}
}
const newsNote=()=>S.news.length?`<p class="note"><b>News since our last update:</b> ${S.news.map(n=>`${esc(n.name)} (${esc(n.team)}) is ${n.out?'out':'back'}`).join(', ')}. ${S.news.length>1?'Those teams\' picks stay':'That team\'s picks stay'} hidden until our numbers catch up.</p>`:'';
const P=()=>B.pickem,legId=x=>x.pid+'|'+x.stat;
/* Every pick at the line in the person's app, when they have typed one in. */
const atLine=x=>{const to=S.moved[legId(x)];return to==null||to===x.line?{...x,keep:true}:{...x,line:to,...E.rateLine(P(),x,to)}};
const picksNow=()=>S.list.filter(x=>!S.news.some(n=>n.team===x.team)).map(atLine);
const slipLegs=()=>{const all=picksNow();return(S.legs||[]).map(id=>all.find(x=>legId(x)===id)).filter(Boolean)};
/* Payouts can differ by state, so a person can type in their own. */
const table=(size,kind=S.kind)=>S.pays[kind+size]||E.payTable(P(),kind,size);
function paysNow(size){
  const pays={power:{...P().power},flex:{...P().flex}},own=S.pays[S.kind+size];
  if(own&&S.kind==='power')pays.power[size]=own[size];else if(own)pays.flex[size]=own;
  return pays;
}
const slipRating=()=>{const c=slipLegs().map(x=>x.chance);return E.rateSlip(c,table(c.length)||{},S.bank)};
/* The chance each pick needs for a slip to break even over time. */
function needed(size,kind){
  const t=table(size,kind);if(!t)return null;let lo=.3,hi=.9;
  for(let i=0;i<30;i++){const m=(lo+hi)/2;if(E.rateSlip(Array(size).fill(m),t,1).back<1)lo=m;else hi=m}
  return hi;
}
const openPicks=()=>picksNow().filter(x=>{const g=P().games.find(g=>g.id===x.game);return g&&!started(g)});
/* Picks already in one of today's tracked slips are not suggested twice. */
const usedToday=()=>new Set(S.bets.filter(b=>b.kind&&b.date===B.date).flatMap(b=>b.legs.map(l=>l.pid+'|'+l.stat)));
function fill(){
  const used=usedToday(),left=openPicks().filter(x=>x.keep&&!used.has(legId(x)));
  S.legs=E.fillSlip(left,P().size).map(legId);if(S.legs.length&&!table(S.legs.length))S.kind='power';
}
function slipCard(){
  const legs=slipLegs(),n=legs.length,t=table(n),r=slipRating(),games=new Set(legs.map(x=>x.game)).size;
  const head=`<div class="top"><h3>Your slip${n?`, ${n} ${n===1?'pick':'picks'}`:''}</h3><div class="row" style="flex-wrap:nowrap"><button data-kind="flex" aria-pressed="${S.kind==='flex'}">Flex</button><button data-kind="power" aria-pressed="${S.kind==='power'}">Power</button></div></div>`;
  const rows=legs.map(x=>`<div class="leg"><div><b>${esc(x.name)}</b><br>${x.side==='more'?'More':'Less'} than <input class="inline" data-line="${legId(x)}" type="number" step="0.5" min="0" inputmode="decimal" aria-label="Line for ${esc(x.name)}" value="${x.line}"> ${NAMES[x.stat]} ${x.keep?`<small>${pct(x.chance)}</small>`:`<span class="warn">Only ${pct(x.chance)}. Swap this one out.</span>`}</div><button data-leg="${legId(x)}">Remove</button></div>`).join('');
  if(!t)return `<div class="card" id="slip">${head}${rows}<p class="s">${n>6?'PrizePicks stops at 6 picks.':`Pick ${S.kind==='flex'?'3':'2'} to 6 players from the list below.`}</p><button data-fill>Fill with the best ${P().size}</button></div>`;
  const pays=Object.entries(t).sort((a,b)=>b[0]-a[0]).map(([k,v])=>`<label class="tick">${k} of ${n} pays <input class="inline" data-pay="${k}" type="number" step="0.05" min="0" inputmode="decimal" value="${v}"> x</label>`).join('');
  return `<div class="card" id="slip">${head}<div>${rows}</div><p class="s">Different line in your app? Tap the number and change it.</p><div class="stats"><div><div class="big ${r.back>1?'up':''}">$${r.back.toFixed(2)}</div><small>average back per $1</small></div><div><div class="big">${pct(r.profit)}</div><small>chance to profit</small></div><div><div class="big">${(r.all*100).toFixed(1)}%</div><small>all ${n} hit</small></div></div>
<div class="row pays">${pays}</div><p class="s">${games<n?'Some picks share a game, and PrizePicks may pay less for that. ':''}If your app shows other payouts, type them in.</p>
<div class="grid"><label>Entry in dollars<input id="slipstake" type="number" min="1" step="1" inputmode="decimal" value="${r.stake||1}"></label></div><div class="row"><button data-fill>Best ${P().size}</button><button class="main" data-trackslip>Track this slip</button></div></div>`;
}
function tiny(x){
  const top=Math.max(x.line*1.25,...x.values,1);
  return `<div class="games" role="img" aria-label="Last ${x.values.length} games">${x.values.map(v=>`<i class="${(x.side==='more'?v>x.line:v<x.line)?'hit':''}" style="height:${Math.max(3,v/top*100)}%" title="${v}"></i>`).join('')}<u style="bottom:${x.line/top*100}%"></u></div>`;
}
function pickCard(x){
  const ten=x.values.slice(-10),g=P().games.find(g=>g.id===x.game),home=x.team===g.home,on=(S.legs||[]).includes(legId(x)),out=B.players.length?outFor(x.team).filter(m=>m.id!==x.pid).slice(0,2).map(last):[];
  return `<article class="card"><div class="top"><div><div class="pick">${x.side==='more'?'More':'Less'} than ${x.line}</div><div>${NAMES[x.stat]}${APP_NAMES[x.stat]?` <small>("${APP_NAMES[x.stat]}")</small>`:''}</div><div><b>${esc(x.name)}</b></div><small>${esc(x.team)} ${home?'vs':'at'} ${esc(home?g.away:g.home)}, ${when(g)}</small></div><div class="side"><div class="price">${pct(x.chance)}</div><small>${x.keep?'chance':'too low now'}</small></div></div>
${tiny(x)}<p class="s">We expect ${x.mean.toFixed(1)}. He averages ${x.average}, and this would have hit in ${ten.filter(v=>x.side==='more'?v>x.line:v<x.line).length} of his last ${ten.length} games.${out.length?` ${esc(out.join(' and '))} out tonight.`:''}</p>
<button data-leg="${legId(x)}" class="${on?'':'main'}" aria-pressed="${on}">${on?'In your slip':'Add to slip'}</button></article>`;
}
function slipRecord(){
  const r=P().record,need=needed(6,'flex');
  if(!r.picks)return '<p>No graded picks yet. Every pick shown within 4 hours of us seeing its line is written down, then graded after the game. None are removed once a game is over.</p>';
  return `<div class="stats"><div><div class="big">${r.hits}-${r.picks-r.hits}</div><small>since ${shortDay(r.since)}</small></div><div><div class="big ${r.hits/r.picks>need?'up':''}">${(r.hits/r.picks*100).toFixed(1)}%</div><small>hit</small></div><div><div class="big">${(need*100).toFixed(1)}%</div><small>needed to profit</small></div></div><p class="s">The true hit rate is likely between ${pct(r.range[0])} and ${pct(r.range[1])}.</p>
<details><summary>Latest graded picks</summary>${P().recent.map(([d,n,st,side,l,a,h])=>`<div class="leg"><div><b>${esc(n)}</b> ${side} than ${l} ${NAMES[st]}<br><small>${shortDay(d)}, finished with ${a}</small></div><span class="gap ${h?'up':''}">${h?'Hit':'Missed'}</span></div>`).join('')}</details>`;
}
function drawSlips(){
  const list=openPicks();if(!S.legs)fill();
  const seen=newest(list),checked=new Set(P().checked.map(c=>c.join('|'))),early=list.length&&!list.some(x=>checked.has(x.game+'|'+x.pid));
  $('slips').innerHTML=`<h2>PrizePicks</h2><p>PrizePicks pays the same however far off its line is. These are the lines furthest from our numbers.</p>${addToHome()}${stuck()}${newsNote()}
${list.length?`${slipCard()}<h3>${list.length} picks</h3><p class="s">Lines seen ${etTime(seen)}, our numbers ${etTime(P().taken)}${S.checkedAt?`, injuries checked ${etTime(S.checkedAt)}`:''}. ${Date.now()-seen>216e5?'The lines are hours old, so many may have moved. ':''}${early?'No sportsbook has posted player lines yet. Picks get a little better once they do. ':''}Before you enter, check that the line is the same and that Less or More is offered.</p><div id="pickcards" class="grid" style="grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr))">${list.slice(0,S.more).map(pickCard).join('')}</div>${list.length>S.more?'<button data-morepicks>Show more</button>':''}`:'<p class="note">No picks to enter right now. New ones show up between 7 and 9 on the morning of a game day.</p>'+underWay()}
<h3 style="margin-top:10px">Paper record</h3>${slipRecord()}${SURE.slips}`;
}
/* The update runs every half hour from 7 AM to 1 AM. Say so when it has not. */
const stuck=()=>Date.now()-new Date(P().taken)>36e6?`<p class="note">Our numbers have not updated since ${etTime(P().taken)}. <a href="https://github.com/ChrisZovko/nba-prop-finder#if-it-stops-updating">Here is how to restart them.</a></p>`:'';
/* Once every game has started, show how today's picks are doing. */
function underWay(){
  const rows=P().today;if(!rows.length)return '';
  return `<h3>Today's picks</h3><div>${rows.map(([n,st,side,l,a,h])=>`<div class="leg"><div><b>${esc(n)}</b><br>${side==='more'?'More':'Less'} than ${l} ${NAMES[st]}${a==null?'':` <small>finished with ${a}</small>`}</div><span class="gap ${h?'up':''}">${h==null?(a==null?'':'Tie'):h?'Hit':'Missed'}</span></div>`).join('')}</div>`;
}
const installed=()=>matchMedia('(display-mode: standalone)').matches||navigator.standalone;
const addToHome=()=>/iphone|ipad/i.test(navigator.userAgent)&&!installed()&&!local.get('homehint',0)?'<div class="note row" style="align-items:center"><span style="flex:3">Want this as an app? Tap Share, then "Add to Home Screen".</span><button data-hidehint>Got it</button></div>':'';
/* ---------------- Games ---------------- */
const BOX=['Min','Pts','Reb','Ast','3s','Stl','Blk','TO'];
const short=n=>{const w=n.split(' ');return w.length>1?w[0][0]+'. '+w.slice(1).join(' '):n};
const lead=(g,m)=>Math.abs(m)<.5?'even':`${m>0?g.home:g.away} by ${Math.abs(m).toFixed(1)}`;
function boxTable(team,rows){
  return rows.length?`<div class="box"><table><thead><tr><th>${esc(team)}</th>${BOX.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(([,n,...v])=>`<tr><td>${esc(short(n))}</td>${v.map((x,i)=>`<td>${i?x.toFixed(1):Math.round(x)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`:'';
}
function gameCard(g){
  const c=g.call,up=c.win>=.5,win=pct(up?c.win:1-c.win);
  return `<article class="card"><small>${esc(g.away)} at ${esc(g.home)}, ${when(g)}</small><div class="score"><div><b>${esc(g.away)}</b><div class="big">${Math.round(c.away)}</div></div><div><b>${esc(g.home)}</b><div class="big">${Math.round(c.home)}</div></div></div>
<div class="split" aria-hidden="true"><i class="${up?'':'ahead'}" style="flex:${1-c.win}"></i><i class="${up?'ahead':''}" style="flex:${c.win}"></i></div><p><b>${esc(up?g.home:g.away)}</b> wins ${win} of the time.</p>
<p class="s">${c.books?`Books: ${esc(lead(g,c.books[0]))}, ${c.books[1]} points in all. `:'No line posted yet. '}Our model alone: ${esc(lead(g,c.ours[0]))}, ${Math.round(c.ours[1])} points.</p>
<details><summary>Projected box score</summary>${g.box.map((rows,i)=>boxTable(i?g.home:g.away,rows)).join('')}<p class="s">Averages for each player if he suits up, so a team's lines add up to a bit more than its score.</p></details></article>`;
}
function drawGames(){
  const today=etDay(Date.now()),days=[...new Set(B.outlook.map(g=>etDay(g.tip)))],keep=days.filter(d=>d>=today);
  $('games').innerHTML=`<h2>Games</h2><p>The likely score of every game, and a box score for everyone expected to play.</p>${(keep.length?keep:days).map(d=>`<h3>${longDay(d)}</h3><div class="grid" style="grid-template-columns:repeat(auto-fill,minmax(min(100%,380px),1fr))">${B.outlook.filter(g=>etDay(g.tip)===d).map(gameCard).join('')}</div>`).join('')||'<p class="note">No games today or tomorrow.</p>'}${SURE.games}`;
}
const longDay=d=>new Date(d+'T12:00:00').toLocaleDateString('en-US',{weekday:'long',month:'long',day:'numeric'});
/* Name the day of the next games on the page, which can be past midnight. */
function header(){
  const now=etDay(Date.now()),plays=d=>B.outlook.some(g=>etDay(g.tip)===d),next=openPicks().map(x=>etDay(P().games.find(g=>g.id===x.game).tip)).sort()[0],day=next>B.date?next:now>B.date&&plays(now)?now:B.date,n=B.outlook.filter(g=>etDay(g.tip)===day).length||(day===B.date?B.games.length:0);
  $('title').textContent=longDay(day).split(',')[0]+"'s props";$('lead').textContent=`${longDay(day).split(', ')[1]}. ${n} ${n===1?'game':'games'}, ${(B.lines.length+S.offers.length).toLocaleString()} lines checked.`;
}
const M=()=>B?.market;
const line=x=>`${x.side==='over'?'Over':'Under'} ${x.line} ${NAMES[x.stat]}`;
const am=d=>odd(E.american(d));
const shortDay=d=>new Date(d+'T12:00:00').toLocaleDateString('en-US',{month:'short',day:'numeric'});
const when=g=>new Date(g.tip).toLocaleDateString('en-US',{weekday:'short',timeZone:'America/New_York'})+' '+clock(g);
function bestList(){
  const o={venues:new Set(S.mine),boost:S.boost/100,now:Date.now()};
  return S.boost?E.boostPicks(M(),o).slice(0,12):E.bestPicks(M(),o);
}
function bestCard(x){
  const g=M().games.find(g=>g.id===x.game),[name,team]=M().players[x.pid],home=team===g.home,row=S.rows.find(r=>r.id===[x.pid,x.stat,x.k,x.side].join('|'));
  return `<article class="card"><div class="top"><div><div class="pick">${esc(line(x))}</div><div><b>${esc(name)}</b></div><small>${esc(team)} ${home?'vs':'at'} ${esc(home?g.away:g.home)}, ${when(g)}</small></div><div class="side"><div class="price">${am(x.raw)}</div><small class="book">${esc(x.venue[1])}</small></div></div>
<div><div class="meter"><i style="width:${x.chance*100}%"></i><b style="left:${x.need*100}%"></b></div><div class="meta" style="margin-top:7px"><span><b>${pct(x.chance)}</b> chance</span><span>needs ${pct(x.need)}</span><span class="gap up">${pts(x.value)}% value</span></div></div>
<p class="s">We expect ${x.mine.toFixed(1)} and the books expect ${x.median.toFixed(1)}. A fair price is ${am(1/x.chance)}. ${S.boost?`With the boost this pays ${am(x.odds)}.`:`Skip it if you see worse than ${am(x.floor)}.`}</p>
<div class="row">${row?`<button data-open="${row.id}">Details</button><button data-slip="${row.id}" aria-pressed="${inSlip(row)}">${inSlip(row)?'In parlay':'+ Parlay'}</button>`:''}<button class="main" data-best="${esc(x.id)}">Track ${money(E.stakeFor(x,S.bank)).replace('.00','')}</button></div></article>`;
}
function record(){
  const r=M().record,done=M().recent;
  if(!r.bets)return `<p>No graded picks yet. ${r.open?`${r.open} are waiting on results.`:'The first ones get written down with the next early prices.'} Every pick is saved at the price it had, and none are ever removed.</p>`;
  return `<div class="stats"><div><div class="big">${r.won}-${r.bets-r.won}</div><small>since ${shortDay(r.since)}</small></div><div><div class="big ${r.profit>0?'up':''}">${(r.profit>0?'+':'')+r.profit.toFixed(1)}</div><small>units, betting 1 each</small></div><div><div class="big">${(r.close==null?'-':pts(r.close)+'%')}</div><small>better than closing prices</small></div></div>
<p class="s">The true return is likely between ${pts(r.range[0])}% and ${pts(r.range[1])}% per dollar. ${r.range[0]>0?'The whole range is above zero.':'That range still includes losing.'}</p>
<details><summary>Latest graded picks</summary>${done.map(([d,n,st,sd,l,b,o,a,w])=>`<div class="leg"><div><b>${esc(n)}</b> ${sd} ${l} ${NAMES[st]}<br><small>${shortDay(d)}, ${esc(b)} ${am(o)}, finished with ${a}</small></div><span class="gap ${w>0?'up':''}">${w>0?'Won':'Lost'}</span></div>`).join('')}</details>`;
}
function drawBest(){
  const live=M().feeds.length,list=S.picks=bestList(),names=live?M().feeds.map(f=>f.name+(f.error?` (${f.error})`:'')).join(', '):'';
  if(!live){$('best').innerHTML='<h2>Best bets</h2><p class="note">Not switched on yet. This page compares every sportsbook at once, so it needs a free price key. <a href="https://github.com/ChrisZovko/nba-prop-finder#switch-on-best-bets-free">Here are the steps.</a> The PrizePicks page works without it.</p>'+SURE.best;return}
  $('best').innerHTML=`<h2>${S.boost?`Best use of a ${S.boost}% boost`:'Best bets'}</h2><p>${S.boost?'A profit boost is worth the most on these lines. Check its limits first: lowest odds, largest stake, and which bets count.':'Sportsbook prices that pay more than the chance we give them, using our model and every other book.'}</p>
<details id="setup" ${S.setup?'open':''}><summary>${S.mine.length} of ${M().venues.length} apps, ${S.boost?S.boost+'% boost':'no boost'}, $${S.bank} set aside</summary><fieldset><legend>Apps you use</legend><div class="chips">${M().venues.map(v=>`<button data-venue="${v[0]}" aria-pressed="${S.mine.includes(v[0])}">${esc(v[1])}</button>`).join('')}</div></fieldset>
<div class="grid"><label>Profit boost<select id="boost">${BOOSTS.map(b=>`<option value="${b}" ${b===S.boost?'selected':''}>${b?b+'%':'None'}</option>`).join('')}</select></label><label>Money set aside for betting<input id="bank" type="number" min="10" step="10" inputmode="decimal" value="${S.bank}"></label></div></details>
<div id="bestcards" class="grid" style="grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr))">${list.map(bestCard).join('')||`<p class="note">Nothing clears the bar right now. Picks show up the evening before and on the morning of a game. They drop off ${M().rules.cutoff[0]} hours before tip-off, because late prices did not pay in our tests.</p>`}</div>
<p class="s">Prices collected ${new Date(M().taken).toLocaleString('en-US',{weekday:'long',hour:'numeric',minute:'2-digit',timeZone:'America/New_York'})} ET, from ${esc(names)}. They move, so check your app before betting.</p>
<h3 style="margin-top:10px">Paper record</h3>${record()}${SURE.best}`;
}
const draw=()=>({slips:drawSlips,best:drawBest,games:drawGames,board:drawBoard,parlay:drawParlay,lineups:drawLineups,bets:drawBets})[S.tab]();
function go(t){if(!B)return;S.tab=t;const at=t==='parlay'||t==='lineups'?'board':t;for(const s of['slips','best','games','board','parlay','lineups','bets'])$(s).hidden=s!==t;for(const b of $('tabs').children)b.setAttribute('aria-pressed',b.dataset.tab===at);draw();scrollTo(0,0)}
const localStore={note:'Private to you, and saved in this browser.',async save(b){S.bets=[b,...S.bets.filter(x=>x.id!==b.id)];local.set('bets',S.bets);if(S.tab==='bets')drawBets()},async remove(id){S.bets=S.bets.filter(x=>x.id!==id);local.set('bets',S.bets);drawBets()}};
async function connect(){
  try{const c=self.claude;if(!c?.use)return;const[db,user]=await Promise.all([c.use('db'),c.use('user')]);if(!db||!user)return;const id=await user.id();if(!id)return;
    const col=db.collection('data/users/'+id),old=S.bets;let off;
    store={note:'Private to you, and saved to your Claude account on every device.',save:b=>col.doc(b.id).set(b).catch(()=>{off?.();store=localStore;return store.save(b)}),remove:x=>col.doc(x).delete()};
    off=col.onSnapshot(s=>{S.bets=s.docs.map(d=>d.data());if(S.tab==='bets')drawBets()},()=>{});
    if(old.length){for(const b of old)await store.save(b);if(store!==localStore)local.set('bets',[])}
  }catch(e){console.warn('Using this browser for storage',e)}
}
function setPreset(n){Object.assign(S.f,PRESETS[n],{preset:n});S.show=PAGE;syncFilters();save();drawBoard()}
const save=()=>local.set('filters2',S.f);
document.addEventListener('click',e=>{
  const b=e.target.closest('button');if(!b){if(e.target===$('sheet'))$('sheet').close();return}
  const d=b.dataset;
  if(d.tab)go(d.tab);
  else if(d.preset)setPreset(d.preset);
  else if(b.id==='toggle'){const h=$('filters').hidden=!$('filters').hidden;b.setAttribute('aria-expanded',!h)}
  else if(b.id==='reset'){S.f=fresh();rescore();setPreset('best')}
  else if(b.id==='more'){S.show+=PAGE;drawBoard()}
  else if(d.stat){const s=S.f.stats;S.f.stats=s.includes(d.stat)?s.filter(x=>x!==d.stat):[...s,d.stat];S.show=PAGE;syncFilters();save();drawBoard()}
  else if(d.open)openSheet(d.open);
  else if('close'in d)$('sheet').close();
  else if(d.venue){S.mine=S.mine.includes(d.venue)?S.mine.filter(x=>x!==d.venue):[...S.mine,d.venue];local.set('mine',S.mine);drawBest()}
  else if('fill'in d){fill();drawSlips();$('slip').scrollIntoView({block:'nearest'})}
  else if(d.kind){S.kind=d.kind;drawSlips()}
  else if(d.leg){const l=S.legs||[],id=d.leg;S.touched=true;if(l.includes(id))S.legs=l.filter(x=>x!==id);else if(l.length>=6)return toast('A slip holds 6 picks. Remove one first.');else{S.legs=[...l,id];toast('Added to your slip')}drawSlips()}
  else if('trackslip'in d)trackSlip();
  else if('morepicks'in d){S.more+=24;drawSlips()}
  else if('hidehint'in d){local.set('homehint',1);drawSlips()}
  else if(d.best){const x=S.picks.find(p=>p.id===d.best),was=S.stake;S.stake=E.stakeFor(x,S.bank);track([{p:{id:x.pid,name:M().players[x.pid][0],game:x.game},stat:x.stat,k:x.k,side:x.side}],E.american(x.odds),x.chance);S.stake=was}
  else if(d.slip){const r=find(d.slip);if(S.slip.includes(d.slip))S.slip=S.slip.filter(x=>x!==d.slip);else{S.slip=S.slip.filter(x=>!(x.startsWith(r.p.id+'|'+r.stat+'|')));S.slip.push(d.slip);toast('Added to parlay')}drawParlay();draw();if($('sheet').open)openSheet(S.sheet)}
  else if(d.track){const r=find(d.track);track([r],r.price,r.chance)}
  else if('trackparlay'in d){const l=S.slip.map(find);track(l,parseOdds(S.payout)??E.american(l.reduce((t,r)=>t*E.decimal(r.price),1)),l.reduce((t,r)=>t*r.chance,1))}
  else if('clear'in d){S.slip=[];S.payout='';drawParlay()}
  else if(d.flip){const p=byId.get(+d.flip);S.flips[p.id]=!isOut(p);local.set('flips-'+B.date,S.flips);rescore();drawParlay();b.setAttribute('aria-pressed',isOut(p));b.textContent=isOut(p)?'Out':'In'}
  else if(d.setprice){const v=parseOdds($('myprice').value);if(!v)return toast('Enter a price like -110 or +150');S.prices[d.setprice]=v;rescore();openSheet(d.setprice);draw()}
  else if(d.delete)store.remove(d.delete).catch(()=>toast('Could not delete that bet'));
});
$('filters').addEventListener('input',e=>{
  const k=e.target.id.slice(2),v=e.target.value;if(!e.target.id.startsWith('f-'))return;
  if(k==='started')S.f.started=e.target.checked;
  else if(k==='lo'||k==='hi'){const o=parseOdds(v);if(!o)return;S.f[k]=o}
  else S.f[k]=['chance','rate','gap','weight','n'].includes(k)?+v:v;
  if(!['text','game','weight','started'].includes(k))S.f.preset='';
  if(k==='weight')rescore();S.show=PAGE;labels();save();drawBoard();
});
$('slips').addEventListener('change',e=>{const{line:id,pay}=e.target.dataset,v=+e.target.value;
  if(pay){const n=slipLegs().length;if(v>=0&&e.target.value!==''){S.pays[S.kind+n]={...table(n),[pay]:v};local.set('pays',S.pays)}return drawSlips()}
  if(!id)return;if(!(v>=0)||e.target.value==='')return drawSlips();S.moved[id]=Math.round(v*2)/2;local.set('moved-'+B.date,S.moved);drawSlips()});
$('best').addEventListener('toggle',e=>{if(e.target.id==='setup')S.setup=e.target.open},true);
$('best').addEventListener('change',e=>{if(e.target.id==='boost')S.boost=+e.target.value;else if(e.target.id==='bank'){S.bank=Math.max(10,+e.target.value||10);local.set('bank',S.bank)}else return;drawBest()});
$('parlay').addEventListener('change',e=>{if(e.target.id==='stake')S.stake=Math.max(0,+e.target.value||0);if(e.target.id==='payout')S.payout=e.target.value;drawParlay()});
$('bets').addEventListener('change',e=>{const d=e.target.dataset,b=S.bets.find(x=>x.id===(d.result||d.stake||d.paid));if(!b)return;const v=e.target.value,change=d.result?{status:v}:d.paid?{paid:v===''?null:Math.max(0,+v||0)}:{stake:Math.max(0,+v||0)};store.save({...b,...change}).then(drawBets).catch(()=>toast('Could not save that change'))});
store=localStore;
/* The file can be missing for a moment while a new version goes live. */
async function load(tries){
  for(;;)try{const r=await fetch('data.json',{cache:'no-cache'});if(!r.ok)throw Error(r.status);return await r.json()}
  catch(e){if(!--tries)throw e;await new Promise(done=>setTimeout(done,1500))}
}
load(5).then(j=>{
  B=j;byId=new Map(B.players.map(p=>[p.id,p]));
  const old=local.get('filters2',null);S.f=fresh();if(old)S.f={...S.f,...old,text:'',game:'all',weight:S.f.weight};S.flips=local.get('flips-'+B.date,{});S.moved=local.get('moved-'+B.date,{});S.pays=local.get('pays',{});S.bets=local.get('bets',[]);S.bank=local.get('bank',500);
  if(M()){const all=M().venues.map(v=>v[0]);S.mine=local.get('mine',all).filter(v=>all.includes(v))}
  setOffers(E.readOffers(P()));header();$('pricenote').textContent=B.oddsNote;
  $('trustnote').textContent=`Our model counts for ${Math.round(E.ownShare(B.weights)*100)}% and the books for the rest. That split is learned from results and updates every day.`;$('f-game').innerHTML='<option value="all">All games</option>'+B.games.map(g=>`<option value="${g.id}">${esc(g.away)} at ${esc(g.home)}, ${clock(g)}</option>`).join('');
  $('f-stats').innerHTML=B.stats.filter(s=>B.lines.some(l=>l[1]===s)).map(s=>`<button data-stat="${s}" style="flex:none">${NAMES[s]}</button>`).join('');
  rescore();syncFilters();drawParlay();const openTab=location.hash.slice(1);go(['slips','best','games','board','bets'].includes(openTab)?openTab:'slips');connect();freshLines();freshNews();
  if('serviceWorker'in navigator&&location.protocol==='https:')navigator.serviceWorker.register('sw.js').catch(()=>{});
}).catch(e=>{$('lead').textContent='The board did not load. Refresh to try again.';console.error(e)});
/* An app left open overnight still shows yesterday, so start it afresh. */
const opened=Date.now(),REOPEN=18e5;
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&Date.now()-opened>REOPEN)location.reload()});
addEventListener('claude:export',e=>e.detail.setRows('#cards',visible().map(r=>({Player:r.p.name,Bet:pick(r),Price:odd(r.price),Chance:pct(r.chance),Needs:pct(r.need),Gap:pts(r.gap),Season:`${r.hits} of ${r.n}`}))));
})();
