// Reusable immediate-feedback questions and small, exactly enumerated shuffle demos.
(function () {
  for (const quiz of document.querySelectorAll('[data-quiz]')) {
    for (const button of quiz.querySelectorAll('button[data-feedback]')) {
      button.addEventListener('click', function () {
        for (const peer of quiz.querySelectorAll('button')) peer.setAttribute('aria-pressed', 'false');
        button.setAttribute('aria-pressed', 'true');
        quiz.querySelector('[role=status]').textContent = button.dataset.feedback;
      });
    }
  }
  function permutations(items) {
    if (!items.length) return [[]];
    return items.flatMap((x, i) => permutations(items.filter((_, j) => i !== j)).map(rest => [x, ...rest]));
  }
  function recall(sets, order) {
    const values = order.slice(1).map((current, i) => {
      const a = sets[current], previous = new Set(sets[order[i]]);
      return a.length ? a.filter(value => previous.has(value)).length / a.length : null;
    }).filter(value => value !== null);
    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  }
  const percent = x => x === null ? '未定义' : (100*x).toFixed(1)+'%';
  for (const demo of document.querySelectorAll('[data-shuffle-demo]')) {
    const select = demo.querySelector('select');
    function render() {
      const option = select.selectedOptions[0], sets = JSON.parse(option.dataset.sets);
      if (sets.length > 7) throw new Error('Exact teaching demo is limited to seven observations.');
      const order = sets.map((_, i) => i), actual = recall(sets, order);
      const results = permutations(order).map(p => recall(sets, p)).filter(x => x !== null);
      const baseline = results.length ? results.reduce((a,b)=>a+b,0)/results.length : null;
      demo.querySelector('[data-sequence]').textContent = sets.map(s=>'{'+s.join(',')+'}').join(' → ');
      demo.querySelector('[data-actual]').textContent = percent(actual);
      demo.querySelector('[data-baseline]').textContent = percent(baseline);
      demo.querySelector('[data-excess]').textContent = actual === null || baseline === null ? '未定义' : (100*(actual-baseline)).toFixed(1)+' 个百分点';
      demo.querySelector('[data-explanation]').textContent = option.dataset.explanation;
    }
    select.addEventListener('change', render); render();
  }
})();
