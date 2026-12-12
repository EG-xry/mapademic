// Exercise the viewer's real input, key, pointer, blur and async lookup handlers.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../web/dev.html'), 'utf8');
function section(start, end) {
  const from = html.indexOf(start), to = html.indexOf(end, from);
  assert.ok(from >= 0 && to > from);
  return html.slice(from, to);
}

function element() {
  const classes = new Set();
  return {
    listeners: {}, children: [], value: '', className: '',
    classList: { add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c) },
    set innerHTML(value) { this.children = []; },
    append(...items) { this.children.push(...items); },
    appendChild(item) { this.append(item); },
    addEventListener(type, fn) { this.listeners[type] = fn; },
    blur() { this.listeners.blur(); },
    querySelector(s) {
      assert.equal(s, '.row.active');
      return this.children.find(el => el.className.includes(' active'));
    },
    scrollIntoView({ block }) { this.scrolled = block; },
  };
}

function lookup(mode) {
  const input = element(), dropdown = element(), picks = [];
  const timers = new Set();
  const results = async q => ['1', '2'].map(n => [q, q, (mode === 'institution' ? 'I' : 'A') + q + n, 0, 0, 8]);
  const c = vm.createContext({
    document: { createElement: element, getElementById: id =>
      id === 'search-input' ? input : id === 'search-dropdown' ? dropdown : element() },
    setTimeout(fn) { timers.add(fn); return fn; }, clearTimeout(fn) { timers.delete(fn); },
    lookupSearchShard: results, fetchInstitutionMatches: results,
    rankSearchEntries: entries => entries, normalize: q => q, stripId: id => id,
    dataFlags: async () => ({ byId: new Map() }),
    updateSearchClearVisibility() {}, map: { flyTo() {} }, toLngLat() {},
    setSearchHighlight: id => picks.push(id), drawCoauthorRays() {},
  });
  vm.runInContext(
    section('const searchInput =', 'let highlightMarker') +
    section('// ---- Search rows (issue #4) ----', '// Rung 3/4') +
    section('function createAuthorLookup(', '// ---- Multi-endpoint Connect engine ----'), c);
  if (mode !== 'main') c.createAuthorLookup(input, dropdown, item => {
    if (item) picks.push(item.id);
  }, { value: mode });
  return {
    input, dropdown, picks,
    type(value) { input.value = value; input.listeners.input(); },
    key(key, composing = false) { input.listeners.keydown({ key, isComposing: composing, preventDefault() {} }); },
    flush() {
      assert.equal(timers.size, 1);
      const [fn] = timers;
      timers.clear();
      return fn();
    },
  };
}

for (const mode of ['main', 'researcher', 'institution']) {
  const prefix = mode === 'institution' ? 'I' : 'A';
  test(mode + ' ignores stale rows and applies Enter to the current query', async () => {
    const h = lookup(mode);
    h.type('1');
    await h.flush();
    const old = h.dropdown.children.at(-1);
    h.type('2');
    assert.ok(h.dropdown.classList.contains('open'));
    old.listeners.mousedown({ preventDefault() {} });
    h.key('Enter');
    assert.deepEqual(h.picks, []);
    await h.flush();
    assert.deepEqual(h.picks, [prefix + '21']);
  });

  test(mode + ' drops late results and queued Enter after edits or blur', async () => {
    const h = lookup(mode);
    h.type('1');
    h.key('Enter');
    const first = h.flush();
    h.type('2');
    await first;
    assert.ok(!h.dropdown.classList.contains('open'));
    await h.flush();
    assert.ok(h.dropdown.classList.contains('open'));
    h.type('3');
    const third = h.flush();
    h.key('Enter');
    h.input.blur();
    await third;
    assert.ok(!h.dropdown.classList.contains('open'));
    assert.deepEqual(h.picks, []);
  });

  test(mode + ' respects composition and scrolls to the keyboard selection', async () => {
    const h = lookup(mode);
    h.type('1');
    await h.flush();
    h.key('Enter', true);
    assert.deepEqual(h.picks, []);
    h.key('ArrowUp');
    assert.equal(h.dropdown.children.at(-1).scrolled, 'nearest');
    h.key('Enter');
    assert.deepEqual(h.picks, [prefix + '12']);
  });
}
