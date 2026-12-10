/* HelioGuard storm replay: the 3D globe (three.js r128, vendored). A visual aid driven only by data/decay.json.
   Every altitude comes from the data (hourly samples, straight lines between them for smooth drawing). The only constants here are
   drawing choices, and the page says so: the height above the surface is EXAGGERATED and the three paths are tilted apart. */
"use strict";
(function () {
  const EARTH_R_KM = 6371;       // mean Earth radius, used only to turn kilometres into scene units
  const EXAG = 10;               // height above the surface is exaggerated by this factor for visibility (labelled on the page)
  const SUB = 8;                 // drawn segments per hour of the data
  const REV_PER_H = 0.25;        // drawn orbital phase advance per hour (not the real orbital period)
  const TILT_DEG = [0, 28, -28]; // each action gets its own tilted path so the three can be told apart
  const STEP_MS = 250;           // play speed: one hour of the replay per step

  const radiusOf = (altKm) => 1 + (altKm / EARTH_R_KM) * EXAG;
  const altOf = (r) => (r - 1) / EXAG * EARTH_R_KM;

  function webglAvailable() {
    try {
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl") || c.getContext("experimental-webgl");
      if (!gl) return false;
      const lose = gl.getExtension("WEBGL_lose_context");
      if (lose) lose.loseContext();
      return typeof window.THREE === "object";
    } catch (e) {
      return false;
    }
  }

  function init(api) {
    const T = window.THREE, D = api.data, el = api.el;
    const host = document.getElementById("globe-canvas");
    const slider = document.getElementById("globe-hour");
    const playBtn = document.getElementById("globe-play");
    const readouts = document.getElementById("globe-readouts");
    const hourLabel = document.getElementById("globe-hour-label");
    const stressBox = document.getElementById("globe-stress");
    const acts = D.scenario.actions;
    const horizon = D.scenario.storm.horizon_h;
    const reentryAlt = D.scenario.reentry_altitude_km;

    const renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setClearColor(0x0a0d12, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    host.append(renderer.domElement);
    renderer.domElement.setAttribute("aria-hidden", "true");

    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(40, 1.6, 0.1, 100);
    camera.position.set(0, 0.7, 4.7);
    camera.lookAt(0, 0, 0);
    const root = new T.Group();
    root.rotation.x = 0.8;
    scene.add(root);
    scene.add(new T.AmbientLight(0x8fa0b5, 0.85));
    const sun = new T.DirectionalLight(0xffffff, 0.9);
    sun.position.set(3, 2, 4);
    scene.add(sun);

    // Earth: a plain dark sphere with a latitude and longitude grid (no image files, so nothing is fetched)
    root.add(new T.Mesh(new T.SphereGeometry(1, 48, 32), new T.MeshPhongMaterial({ color: 0x14304f, emissive: 0x06111e, shininess: 8 })));
    const gridMat = new T.LineBasicMaterial({ color: 0x2f6296, transparent: true, opacity: 0.55 });
    const loop = (pts, mat) => new T.Line(new T.BufferGeometry().setFromPoints(pts), mat);
    for (let lat = -60; lat <= 60; lat += 30) {
      const pts = [], y = Math.sin(lat * Math.PI / 180), rr = 1.003 * Math.cos(lat * Math.PI / 180);
      for (let i = 0; i <= 96; i++) { const a = i / 96 * 2 * Math.PI; pts.push(new T.Vector3(rr * Math.cos(a), 1.003 * y, rr * Math.sin(a))); }
      root.add(loop(pts, gridMat));
    }
    for (let lon = 0; lon < 180; lon += 30) {
      const pts = [];
      for (let i = 0; i <= 96; i++) { const a = i / 96 * 2 * Math.PI; pts.push(new T.Vector3(1.003 * Math.cos(a) * Math.cos(lon * Math.PI / 180), 1.003 * Math.sin(a), 1.003 * Math.cos(a) * Math.sin(lon * Math.PI / 180))); }
      root.add(loop(pts, gridMat));
    }
    root.add(new T.Mesh(new T.SphereGeometry(1.06, 48, 32), new T.MeshBasicMaterial({ color: 0x4aa3ff, transparent: true, opacity: 0.07, side: T.BackSide })));

    // the re-entry level, as one red ring on each of the three tilted planes
    const redMat = new T.LineBasicMaterial({ color: api.reentryColor, transparent: true, opacity: 0.7 });
    TILT_DEG.slice(0, acts.length).forEach((deg) => {
      const pts = [], r = radiusOf(reentryAlt);
      for (let i = 0; i <= 128; i++) { const a = i / 128 * 2 * Math.PI; pts.push(new T.Vector3(r * Math.cos(a), 0, r * Math.sin(a)).applyAxisAngle(new T.Vector3(1, 0, 0), deg * Math.PI / 180)); }
      root.add(loop(pts, redMat));
    });

    // trails and satellites for both scenarios, all built from decay.json
    const groups = {}, trails = {}, sats = {}, info = {};
    for (const scen of ["calm", "storm"]) {
      const g = new T.Group();
      g.visible = scen === "calm";
      root.add(g);
      groups[scen] = g; trails[scen] = {}; sats[scen] = {}; info[scen] = {};
      acts.forEach((a, ai) => {
        const ser = D.decay.scenarios[scen].actions[a.id];
        const n = ser.altitudes_km.length, total = (n - 1) * SUB + 1;
        const tilt = TILT_DEG[ai] * Math.PI / 180, xAxis = new T.Vector3(1, 0, 0);
        const pos = new Float32Array(total * 3), alts = [];
        const place = (k, alt, hours) => {
          const v = new T.Vector3(Math.cos(hours * REV_PER_H * 2 * Math.PI), 0, Math.sin(hours * REV_PER_H * 2 * Math.PI))
            .multiplyScalar(radiusOf(alt)).applyAxisAngle(xAxis, tilt);
          pos.set([v.x, v.y, v.z], k * 3);
        };
        for (let i = 0; i < n - 1; i++) {
          for (let s = 0; s < SUB; s++) {
            const f = s / SUB;
            place(i * SUB + s, ser.altitudes_km[i] + (ser.altitudes_km[i + 1] - ser.altitudes_km[i]) * f,
              ser.times_h[i] + (ser.times_h[i + 1] - ser.times_h[i]) * f);
          }
        }
        place(total - 1, ser.altitudes_km[n - 1], ser.times_h[n - 1]);
        const geo = new T.BufferGeometry();
        geo.setAttribute("position", new T.BufferAttribute(pos, 3));
        geo.setDrawRange(0, 1);
        const colour = new T.Color(api.colors[a.id]);
        const line = new T.Line(geo, new T.LineBasicMaterial({ color: colour }));
        g.add(line);
        const sat = new T.Mesh(new T.SphereGeometry(0.045, 16, 12), new T.MeshBasicMaterial({ color: colour }));
        g.add(sat);
        trails[scen][a.id] = { line, geo, pos, total, n };
        sats[scen][a.id] = sat;
        info[scen][a.id] = ser;
      });
    }

    // ---- state and drawing ------------------------------------------------------------------------------------------------
    const S = { scenario: "calm", hour: 0, timer: null };
    slider.max = String(horizon);

    function render() {
      const w = host.clientWidth || 640, h = Math.round(w / 1.6);
      renderer.setSize(w, h, false);
      renderer.domElement.style.width = "100%";
      renderer.domElement.style.height = "auto";
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    }

    function alive(scen, id, hour) {
      const ser = info[scen][id];
      return !(ser.reentered && hour >= ser.times_h[ser.times_h.length - 1]);
    }

    function update() {
      const scen = S.scenario, hour = S.hour;
      groups.calm.visible = scen === "calm";
      groups.storm.visible = scen === "storm";
      acts.forEach((a) => {
        const tr = trails[scen][a.id], ser = info[scen][a.id], ok = alive(scen, a.id, hour);
        const count = ok ? hour * SUB + 1 : tr.total;
        tr.geo.setDrawRange(0, count);
        const sat = sats[scen][a.id];
        sat.visible = ok;
        if (ok) sat.position.set(tr.pos[hour * SUB * 3], tr.pos[hour * SUB * 3 + 1], tr.pos[hour * SUB * 3 + 2]);
      });
      // readouts: each number is a data sample, keyed to decay.json like every other number on the page
      readouts.replaceChildren();
      acts.forEach((a, ai) => {
        const base = `decay:scenarios.${scen}.actions.${a.id}`, ok = alive(scen, a.id, hour);
        readouts.append(el("li", { "data-globe-action": a.id },
          el("span", { class: "sw", "data-globe-action": a.id, style: `background:${api.colors[a.id]}` }),
          api.txt(`scenario:actions.${ai}.label`), ": ",
          ok ? [api.num(`${base}.altitudes_km.${hour}`, 0), " km"]
             : [el("span", { class: "bad" }, "re-entered"), " after ", api.num(`${base}.reentry_hour`, 1), " hours"]));
      });
      hourLabel.replaceChildren("Hour ", api.num(`decay:scenarios.calm.actions.raise_orbit.times_h.${hour}`, 0));
      stressBox.hidden = scen !== "storm";
      slider.value = String(hour);
      render();
    }

    function setHour(h) { S.hour = Math.max(0, Math.min(horizon, Math.round(h))); update(); }
    function setPlaying(on) {
      if (S.timer) { clearInterval(S.timer); S.timer = null; }
      playBtn.setAttribute("aria-pressed", on ? "true" : "false");
      playBtn.textContent = on ? "Pause" : "Play";
      if (!on) return;
      if (S.hour >= horizon) setHour(0);
      S.timer = setInterval(() => {
        if (S.hour >= horizon) { setPlaying(false); return; }
        setHour(S.hour + 1);
      }, STEP_MS);
    }

    stressBox.replaceChildren(api.stressLabel());
    slider.addEventListener("input", () => setHour(Number(slider.value)));
    playBtn.addEventListener("click", () => setPlaying(playBtn.getAttribute("aria-pressed") !== "true"));
    document.querySelectorAll("input[name=globe-scen]").forEach((r) => r.addEventListener("change", () => { if (r.checked) { S.scenario = r.value; update(); } }));

    // turn the globe: drag, or arrow keys when the globe has focus
    let drag = null;
    host.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY }; host.setPointerCapture(e.pointerId); });
    host.addEventListener("pointermove", (e) => {
      if (!drag) return;
      root.rotation.y += (e.clientX - drag.x) * 0.008;
      root.rotation.x = Math.max(-1.3, Math.min(1.3, root.rotation.x + (e.clientY - drag.y) * 0.008));
      drag = { x: e.clientX, y: e.clientY };
      render();
    });
    host.addEventListener("pointerup", () => { drag = null; });
    host.addEventListener("keydown", (e) => {
      const k = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[e.key];
      if (!k) return;
      e.preventDefault();
      root.rotation.y += k[0];
      root.rotation.x = Math.max(-1.3, Math.min(1.3, root.rotation.x + k[1]));
      render();
    });
    if (window.ResizeObserver) new ResizeObserver(() => render()).observe(host);

    // read the numbers back out of the live scene (used by the tests): radii come from the vertex positions, not from the data
    function vlen(arr, k) { return Math.hypot(arr[k * 3], arr[k * 3 + 1], arr[k * 3 + 2]); }
    window.__hgGlobe = {
      ready: true,
      state() {
        const scen = S.scenario, out = { scenario: scen, hour: S.hour, playing: !!S.timer, exaggeration: EXAG, earthRadiusKm: EARTH_R_KM,
          subdivisions: SUB, satellites: {}, trails: { calm: {}, storm: {} } };
        acts.forEach((a) => {
          const sat = sats[scen][a.id];
          out.satellites[a.id] = { visible: sat.visible, reentered: !alive(scen, a.id, S.hour),
            altitudeKm: altOf(sat.position.length()), color: "#" + sat.material.color.getHexString() };
        });
        for (const sc of ["calm", "storm"]) acts.forEach((a) => {
          const tr = trails[sc][a.id];
          out.trails[sc][a.id] = { altitudeKm: Array.from({ length: tr.total }, (_, k) => altOf(vlen(tr.pos, k))), drawn: tr.geo.drawRange.count };
        });
        return out;
      },
    };
    update();
    return true;
  }

  window.HGGlobe = { webglAvailable, init };
})();
