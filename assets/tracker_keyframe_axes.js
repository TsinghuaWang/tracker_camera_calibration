(function (root) {
  'use strict';
  const colors = ['#d62728', '#2ca02c', '#1f77b4'];
  const axes = ['X', 'Y', 'Z'];
  function geometry(group, axis, length, selected, boundaries) {
    const x = [], y = [], z = [], text = [], customdata = [];
    const points = group.poses.filter(p =>
      (boundaries || typeof p.key === 'number') && (selected === 'all' || String(p.key) === selected));
    function append(v, label, pose, direction) {
      x.push(v ? v[0] : null); y.push(v ? v[1] : null); z.push(v ? v[2] : null);
      text.push(label || '');
      customdata.push(pose ? [group.run, pose.key, ...pose.p, ...direction, group.role] : null);
    }
    for (const pose of points) {
      const d = pose.R.map(row => row[axis]);
      const side = pose.R.map(row => row[(axis + 1) % 3]);
      const tip = pose.p.map((v, j) => v + length * d[j]);
      const wing = sign => pose.p.map((v, j) => v + length * (0.78 * d[j] + sign * 0.09 * side[j]));
      append(pose.p, '', pose, d); append(tip, '+' + axes[axis] + '_T', pose, d); append(null);
      append(wing(1), '', pose, d); append(tip, '', pose, d); append(wing(-1), '', pose, d); append(null);
    }
    return {x, y, z, text, customdata};
  }
  function install(config) {
    let attempts = 0;
    function start() {
      const gd = document.getElementById(config.figure);
      if (!gd || !gd.data || !gd._fullLayout || typeof gd.on !== 'function') {
        if (++attempts < 500) setTimeout(start, 20);
        return;
      }
      if (gd._trackerKeyframeAxesInstalled) return;
      gd._trackerKeyframeAxesInstalled = true;
      const ui = document.createElement('section');
      ui.className = 'tracker-pose-axes-controls';
      ui.style.cssText = 'font:14px/1.8 system-ui;padding:10px 16px;border:1px solid #ccd9e6;background:#f5f9ff;margin:10px 0;';
      ui.innerHTML = '<label><input data-control="show" type="checkbox" checked> 显示Tracker关键帧三轴</label>　' +
        '<label>轴长 <input data-control="length" type="range" min="10" max="120" step="5" value="40"> ' +
        '<output data-control="value">40 mm</output></label>　' +
        '<label>关键点 <select data-control="key"><option value="all">全部</option></select></label>　' +
        '<label><input data-control="boundaries" type="checkbox" checked> 含S/E</label>　' +
        '<label><input data-control="labels" type="checkbox"> 显示轴端标签</label>　' +
        '<span style="color:#d62728">■ +X_T</span>　<span style="color:#2ca02c">■ +Y_T</span>　<span style="color:#1f77b4">■ +Z_T</span>';
      gd.parentNode.insertBefore(ui, gd);
      const controls = Object.fromEntries(['show', 'length', 'value', 'key', 'boundaries', 'labels'].map(k => [k, ui.querySelector('[data-control="' + k + '"]')]));
      const keys = [...new Set(config.groups.flatMap(g => g.poses.map(p => p.key)))];
      keys.sort((a, b) => typeof a === 'number' && typeof b === 'number' ? a-b : String(a).localeCompare(String(b)));
      for (const key of keys) {
        const option = document.createElement('option'); option.value = String(key);
        option.textContent = typeof key === 'number' ? String(key) : key === 'start' ? 'S起始' : 'E返回';
        controls.key.appendChild(option);
      }
      const first = gd.data.length, overlays = [];
      config.groups.forEach((group, gi) => {
        axes.forEach((axis, ai) => overlays.push(Object.assign(geometry(group, ai, 40, 'all', true), {
          type: 'scatter3d', scene: group.scene, mode: 'lines', connectgaps: false,
          line: {color: colors[ai], width: 4}, textfont: {color: colors[ai], size: 10},
          name: group.run + ' ' + group.role + ' +' + axis + '_T',
          legendgroup: gd.data[group.source].legendgroup || ('tracker_axes_' + gi), showlegend: false,
          visible: gd.data[group.source].visible !== false && gd.data[group.source].visible !== 'legendonly',
          meta: {role: 'tracker_keyframe_axis', source: group.source, group: gi, axis},
          hovertemplate: '第%{customdata[0]}轮 · 关键点%{customdata[1]} · %{customdata[8]}' +
            '<br>Tracker原点 / mm = (%{customdata[2]:.3f}, %{customdata[3]:.3f}, %{customdata[4]:.3f})' +
            '<br>+' + axis + '_T单位方向 = (%{customdata[5]:.4f}, %{customdata[6]:.4f}, %{customdata[7]:.4f})<extra></extra>'
        })));
      });
      let pending = false;
      function syncVisibility() {
        if (pending) return;
        pending = true;
        (root.requestAnimationFrame || (f => setTimeout(f, 0)))(() => {
          pending = false;
          const indices = [], values = [], modes = [];
          config.groups.forEach((group, gi) => {
            const source = gd.data[group.source];
            const selected = group.poses.some(p => (controls.boundaries.checked || typeof p.key === 'number') && (controls.key.value === 'all' || String(p.key) === controls.key.value));
            const visible = !!controls.show.checked && selected && source.visible !== false && source.visible !== 'legendonly';
            const mode = controls.labels.checked ? 'lines+text' : 'lines';
            for (let ai=0; ai<3; ai++) {
              const i=first+gi*3+ai, tr=gd.data[i];
              if (tr && (tr.visible !== visible || tr.mode !== mode)) { indices.push(i); values.push(visible); modes.push(mode); }
            }
          });
          if (indices.length) Plotly.restyle(gd, {visible: values, mode: modes}, indices);
        });
      }
      function redraw() {
        const length = Number(controls.length.value);
        controls.value.textContent = length + ' mm';
        const indices=[], update={x:[], y:[], z:[], text:[], customdata:[]};
        config.groups.forEach((group, gi) => axes.forEach((_, ai) => {
          const item=geometry(group, ai, length, controls.key.value, controls.boundaries.checked);
          indices.push(first+gi*3+ai);
          for (const key of Object.keys(update)) update[key].push(item[key]);
        }));
        Plotly.restyle(gd, update, indices).then(syncVisibility);
      }
      Plotly.addTraces(gd, overlays).then(() => {
        gd.on('plotly_restyle', syncVisibility); gd.on('plotly_update', syncVisibility);
        controls.show.addEventListener('change', syncVisibility);
        controls.labels.addEventListener('change', syncVisibility);
        controls.length.addEventListener('input', redraw);
        controls.key.addEventListener('change', redraw);
        controls.boundaries.addEventListener('change', redraw);
        syncVisibility();
      });
    }
    start();
  }
  root.TrackerKeyframeAxes = {install, geometry};
})(typeof window === 'undefined' ? globalThis : window);
