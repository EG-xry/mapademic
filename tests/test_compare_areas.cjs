const { test } = require('node:test');
const assert = require('node:assert/strict');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname, '../web/dev.html'), 'utf8');
const vm = require('node:vm');
const section = (a,b) => html.slice(html.indexOf(a), html.indexOf(b, html.indexOf(a)));

test('compare only on request, preserve IDs and retry missing areas without repeating hits', async () => {
  const calls = [];
  const element = () => ({ isConnected:true, children:[], addEventListener(){},
    append(...items){this.children.push(...items);}, querySelector(){return null;} });
  const c = vm.createContext({ document:{createElement:element}, stripId:id=>id.split('/').pop(),
    dataFlags:async()=>null, flagForId:()=>null, legendLoaded:Promise.resolve(),
    areaName:(community,sub)=>community+' / '+sub,
    fetchZ9Entry:async (id,x,y)=>{
      calls.push([id,x,y]);
      if (id==='A2' && calls.length===2) throw Error('unavailable');
      return ['Lee',id,x,y,0,4,id==='A1'?1:2];
    } });
  vm.runInContext(section('// ---- Search rows (issue #4) ----','// ---- End search rows ----')+
    section('async function pooled(', '// The whole list-length index'),c);
  const entries=[1,2,3].map(i=>['lee','Lee','https://openalex.org/A'+i,i/10,.5,20,'U']);
  const rows=entries.map(e=>c.researcherRow(e,false,()=>{}));
  rows[2].isConnected=false;
  const button={isConnected:true, closest:()=>({parentElement:{querySelectorAll:()=>rows}})};
  assert.equal(calls.length,0);
  await c.compareResearcherAreas(button);
  assert.deepEqual(calls,[['A1',.1,.5],['A2',.2,.5]]);
  assert.match(rows[0].children.at(-1).textContent,/4 \/ 1 .*A1/);
  assert.match(rows[1].children.at(-1).textContent,/unavailable .*A2/);
  assert.equal(button.disabled,false);
  await c.compareResearcherAreas(button);
  assert.equal(calls.length,3);
  assert.equal(button.disabled,true);
  assert.match(c.researcherRow(entries[1],true,()=>{}).children.at(-1).textContent,/4 \/ 2 .*A2/);
});
