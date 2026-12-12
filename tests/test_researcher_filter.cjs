const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname, '../web/dev.html'), 'utf8');
const section = (a,b) => html.slice(html.indexOf(a), html.indexOf(b, html.indexOf(a)));
const c = vm.createContext({});
vm.runInContext(section('function normalize(name)', 'const SEARCH_DIR') +
  section('function tokenMatch(', 'const searchInput =') +
  section('function researcherQuery(', 'function citationsText('), c);
const row = (i, school) => ['wei wang', 'Wei Wang', 'A'+i, .5, .5, 300-i, school];
const data = Array.from({length:27}, (_,i) => row(i, i<25 ? 'Oxford University' : 'Stanford University'));
function matches(query, entries = data) {
  const {norm,institution} = c.researcherQuery(query);
  return Array.from(c.rankSearchEntries(entries, norm, institution), e => e[2]);
}
test('filter by snapshot institution before paging, preserving exact IDs and rank', () => {
  assert.deepEqual(matches('Wei Wang @ sta uni', [...data,data[25]]), ['A25','A26']);
  assert.deepEqual(matches('Wei Wang@OXFORD').length,25);
  assert.equal(matches('Wei Wang @ missing').length,0);
  assert.equal(matches('Wei Wang').length,27);
  assert.equal(c.researcherQuery('Wei Wang @ Stanford').norm,'wei wang');
});
test('word prefixes handle diacritics, punctuation, false substrings and absent affiliations', () => {
  const rows = [row(1,'Université de Montréal'),row(2,'Detection Limit'),row(3).slice(0,6)];
  assert.deepEqual(matches('Wei @ montreal univ',rows),['A1']);
  assert.deepEqual(matches('Wei @ MIT',rows),[]);
  assert.deepEqual(matches('Wei @ ',rows),['A1','A2','A3']);
  assert.deepEqual(matches('Li @ montreal',rows),[]);
});
test('bounded pages include the last partial page, reset on a new query', () => {
  const p = c.researcherPage(data, 'Wei Wang');
  assert.equal(c.pageRows(p).length,12);
  p.start = 12;
  assert.equal(c.pageRows(p)[0][2],'A12');
  p.start = 24;
  assert.equal(c.pageRows(p).length,3);
  assert.equal(c.researcherPage(data, 'Wei').start,0);
});
