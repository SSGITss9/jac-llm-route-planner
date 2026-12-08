/**
 * Route Planner Interactive Map UI
 * Leaflet map visualization and multi-algorithm routing client.
 */

(function () {
  'use strict';

  // State
  let map = null;
  let tileLayer = null;
  let currentCityData = null;
  let allCities = [];

  let fromTarget = null; // {node, lat, lon, name}
  let toTarget = null;   // {node, lat, lon, name}
  let mapClickMode = null; // 'from' | 'to' | 'trip' | null
  let plannerMode = 'route'; // 'route' | 'trip'
  let tripStops = []; // ordered list of {node?, lat?, lon?, name, name_zh?, name_en?, name_source?}
  let labelMode = 'local'; // 'local' | 'en' (Chongqing only)
  let lastFacts = null;
  let lastTripFacts = null;
  let chongqingPlacesCache = null;

  // Map layers
  let originMarker = null;
  let destMarker = null;
  let routeLayer = null;
  let altRouteLayers = [];
  let tripLayers = [];
  let tripPreviewMarkers = [];
  let enLabelLayers = [];
  // English label candidates; which ones are shown is decided per zoom level by layoutEnLabels()
  let enLabelCandidates = [];
  const EN_LABEL_MIN_ZOOM = 13; // below this a city-wide trip has no room for labels

  const LEG_COLORS = [
    '#0284c7',
    '#16a34a',
    '#ea580c',
    '#9333ea',
    '#e11d48',
    '#0d9488',
    '#ca8a04',
    '#4f46e5',
    '#db2777',
    '#2563eb',
  ];

  // Dynamic Labels toggle elements (Chongqing only)
  let labelsModeGroup = null;
  let labelsLocalBtn = null;
  let labelsEnBtn = null;

  // DOM Elements
  const askInput = document.getElementById('ask-input');
  const askModelSelect = document.getElementById('ask-model-select');
  const askBtn = document.getElementById('ask-btn');
  const askResult = document.getElementById('ask-result');
  const askExplanation = document.getElementById('ask-explanation');
  const askMeta = document.getElementById('ask-meta');
  const askErrors = document.getElementById('ask-errors');

  const modeRouteBtn = document.getElementById('mode-route-btn');
  const modeTripBtn = document.getElementById('mode-trip-btn');
  const routeWaypointsFieldset = document.getElementById('route-waypoints-fieldset');
  const tripWaypointsFieldset = document.getElementById('trip-waypoints-fieldset');
  const methodOptionGroup = document.getElementById('method-option-group');
  const altOptionGroup = document.getElementById('alt-option-group');

  const tripStopInput = document.getElementById('trip-stop-input');
  const tripStopSuggestions = document.getElementById('trip-stop-suggestions');
  const addTripMapBtn = document.getElementById('add-trip-map-btn');
  const tripStopsList = document.getElementById('trip-stops-list');
  const tripStopsEmpty = document.getElementById('trip-stops-empty');
  const tripModeSelect = document.getElementById('trip-mode-select');
  const tripKeepOrder = document.getElementById('trip-keep-order');

  const tripResultsSection = document.getElementById('trip-results-section');
  const tripResDistance = document.getElementById('trip-res-distance');
  const tripResTime = document.getElementById('trip-res-time');
  const tripSavingRow = document.getElementById('trip-saving-row');
  const tripResSaving = document.getElementById('trip-res-saving');
  const tripResOptimality = document.getElementById('trip-res-optimality');
  const tripOrderList = document.getElementById('trip-order-list');
  const tripWarningsContainer = document.getElementById('trip-warnings-container');
  const tripLegsList = document.getElementById('trip-legs-list');
  const citySelect = document.getElementById('city-select');
  const fromInput = document.getElementById('from-input');
  const toInput = document.getElementById('to-input');
  const fromSuggestions = document.getElementById('from-suggestions');
  const toSuggestions = document.getElementById('to-suggestions');
  const setFromMapBtn = document.getElementById('set-from-map-btn');
  const setToMapBtn = document.getElementById('set-to-map-btn');
  const swapBtn = document.getElementById('swap-btn');
  const weightSelect = document.getElementById('weight-select');
  const methodSelect = document.getElementById('method-select');
  const altSelect = document.getElementById('alt-select');
  const basemapToggle = document.getElementById('basemap-toggle');
  const routeBtn = document.getElementById('route-btn');
  const clearBtn = document.getElementById('clear-btn');
  const statusBanner = document.getElementById('status-banner');
  const resultsSection = document.getElementById('results-section');
  const mapClickIndicator = document.getElementById('map-click-indicator');
  const mapClickTargetSpan = document.getElementById('map-click-target');
  const cancelMapClickBtn = document.getElementById('cancel-map-click');

  // Result Elements
  const resDistance = document.getElementById('res-distance');
  const resTime = document.getElementById('res-time');
  const resMethod = document.getElementById('res-method');
  const resReason = document.getElementById('res-reason');
  const resCompute = document.getElementById('res-compute');
  const resSettled = document.getElementById('res-settled');
  const warningsContainer = document.getElementById('warnings-container');
  const alternativesSummary = document.getElementById('alternatives-summary');
  const alternativesList = document.getElementById('alternatives-list');
  const roadsList = document.getElementById('roads-list');

  // Debounce helper
  function debounce(fn, delayMs) {
    let timer = null;
    return function (...args) {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), delayMs);
    };
  }

  // Show status / error banner
  function showBanner(message, type = 'error') {
    statusBanner.className = `status-banner ${type}`;
    statusBanner.textContent = message;
    statusBanner.hidden = false;
  }

  // Error banner with "Did you mean" buttons; onPick(name) is called with the chosen name.
  function showDidYouMeanBanner(message, suggestions, onPick) {
    showBanner(message, 'error');
    if (!suggestions || !suggestions.length) return;
    const box = document.createElement('div');
    box.className = 'ask-suggestions';
    const t = document.createElement('div');
    t.textContent = 'Did you mean:';
    box.appendChild(t);
    suggestions.slice(0, 5).forEach((s) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ask-chip';
      b.textContent = s.name;
      b.addEventListener('click', () => onPick(s));
      box.appendChild(b);
    });
    statusBanner.appendChild(box);
  }

  async function fetchDidYouMean(q) {
    if (!currentCityData || !q) return [];
    try {
      const r = await fetch(
        `/api/map/didyoumean?city=${encodeURIComponent(currentCityData.key)}&q=${encodeURIComponent(q)}`,
      );
      const d = await r.json();
      return d.suggestions || [];
    } catch {
      return [];
    }
  }

  // "Guanyinqiao (观音桥)" -> "Guanyinqiao"; the planner finds either form
  function plainName(name) {
    return String(name).replace(/\s+\([^()]*[\u3400-\u9fff][^()]*\)$/, '');
  }

  function hideBanner() {
    statusBanner.hidden = true;
    statusBanner.textContent = '';
  }

  function isChongqing() {
    return Boolean(currentCityData && currentCityData.key === 'chongqing_core');
  }

  function isEnglishMode() {
    return isChongqing() && labelMode === 'en';
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatBilingual(en, zh) {
    if (en && zh && en !== zh) return `${en} (${zh})`;
    return en || zh || '';
  }

  // Format a planner.py label (which for Chongqing is "English (中文)") according to Local/English mode
  let zhToEn = null;
  function englishForLocal(zh) {
    if (!Array.isArray(chongqingPlacesCache) || !chongqingPlacesCache.length) return '';
    if (!zhToEn) {
      zhToEn = new Map();
      chongqingPlacesCache.forEach((p) => {
        if (p.zh && p.en && !zhToEn.has(p.zh)) zhToEn.set(p.zh, p.en);
      });
    }
    return zhToEn.get(zh) || '';
  }

  function formatPlannerLabel(label) {
    const s = String(label || '');
    if (isChongqing() && !isEnglishMode()) {
      const m = s.match(/^.+\s+\(([^()]+)\)$/);
      if (m) return m[1];
    }
    // English mode: a bare local name (e.g. a stop label "磁器口") gets its English name in front
    if (isEnglishMode() && /[\u3400-\u9fff]/.test(s) && !/\(/.test(s)) {
      const en = englishForLocal(s.trim());
      if (en) return `${en} (${s})`;
    }
    return s;
  }

  function setPlannerMode(mode) {
    plannerMode = mode === 'trip' ? 'trip' : 'route';
    const isTrip = plannerMode === 'trip';
    if (modeRouteBtn) modeRouteBtn.setAttribute('aria-pressed', isTrip ? 'false' : 'true');
    if (modeTripBtn) modeTripBtn.setAttribute('aria-pressed', isTrip ? 'true' : 'false');
    if (routeWaypointsFieldset) routeWaypointsFieldset.hidden = isTrip;
    if (tripWaypointsFieldset) tripWaypointsFieldset.hidden = !isTrip;
    if (methodOptionGroup) methodOptionGroup.hidden = isTrip;
    if (altOptionGroup) altOptionGroup.hidden = isTrip;
    routeBtn.textContent = isTrip ? 'Plan Trip' : 'Find Route';
    exitMapClickMode();
  }

  function initLabelsToggle() {
    const optionsGrid = document.querySelector('.options-grid');
    if (!optionsGrid || document.getElementById('labels-mode-group')) return;

    const group = document.createElement('div');
    group.className = 'form-group labels-toggle-group';
    group.id = 'labels-mode-group';
    group.hidden = true;

    const lbl = document.createElement('label');
    lbl.id = 'labels-mode-label';
    lbl.textContent = 'Labels';

    const seg = document.createElement('div');
    seg.className = 'labels-segmented';
    seg.setAttribute('role', 'group');
    seg.setAttribute('aria-labelledby', 'labels-mode-label');

    const localBtn = document.createElement('button');
    localBtn.type = 'button';
    localBtn.id = 'labels-local-btn';
    localBtn.className = 'labels-seg-btn';
    localBtn.textContent = 'Local';
    localBtn.setAttribute('aria-pressed', 'true');

    const enBtn = document.createElement('button');
    enBtn.type = 'button';
    enBtn.id = 'labels-en-btn';
    enBtn.className = 'labels-seg-btn';
    enBtn.textContent = 'English';
    enBtn.setAttribute('aria-pressed', 'false');

    seg.appendChild(localBtn);
    seg.appendChild(enBtn);
    group.appendChild(lbl);
    group.appendChild(seg);
    optionsGrid.appendChild(group);

    labelsModeGroup = group;
    labelsLocalBtn = localBtn;
    labelsEnBtn = enBtn;

    localBtn.addEventListener('click', () => setLabelMode('local'));
    enBtn.addEventListener('click', () => setLabelMode('en'));
  }

  function setLabelMode(mode) {
    labelMode = mode === 'en' ? 'en' : 'local';
    if (labelsLocalBtn) labelsLocalBtn.setAttribute('aria-pressed', labelMode === 'local' ? 'true' : 'false');
    if (labelsEnBtn) labelsEnBtn.setAttribute('aria-pressed', labelMode === 'en' ? 'true' : 'false');
    renderTripStopsList();
    if (lastTripFacts) {
      renderTripResultsPanel(lastTripFacts);
      updateEnglishMapLabels(lastTripFacts);
    } else if (lastFacts) {
      renderRoadsList(lastFacts);
      updateEnglishMapLabels(lastFacts);
    }
  }

  function clearEnglishMapLabels() {
    enLabelLayers.forEach((l) => map.removeLayer(l));
    enLabelLayers = [];
    enLabelCandidates = [];
  }

  function haversineM(lat1, lon1, lat2, lon2) {
    const R = 6371009;
    const toRad = Math.PI / 180;
    const dLat = (lat2 - lat1) * toRad;
    const dLon = (lon2 - lon1) * toRad;
    const a =
      Math.sin(dLat / 2) * Math.sin(dLat / 2) +
      Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return 2 * R * Math.asin(Math.sqrt(a));
  }

  function pointToSegmentDistM(pLat, pLon, aLat, aLon, bLat, bLon) {
    const cosLat = Math.cos(((aLat + bLat) * 0.5 * Math.PI) / 180);
    const mPerDegLat = 111320;
    const mPerDegLon = 111320 * cosLat;
    const px = (pLon - aLon) * mPerDegLon;
    const py = (pLat - aLat) * mPerDegLat;
    const bx = (bLon - aLon) * mPerDegLon;
    const by = (bLat - aLat) * mPerDegLat;
    const lenSq = bx * bx + by * by;
    let t = 0;
    if (lenSq > 1e-9) {
      t = Math.max(0, Math.min(1, (px * bx + py * by) / lenSq));
    }
    const dx = px - t * bx;
    const dy = py - t * by;
    return Math.sqrt(dx * dx + dy * dy);
  }

  function pointAlongGeometry(geom, cumDists, targetDistM) {
    if (!geom || geom.length === 0) return null;
    if (targetDistM <= 0) return geom[0];
    const total = cumDists[cumDists.length - 1];
    if (targetDistM >= total) return geom[geom.length - 1];
    for (let i = 1; i < cumDists.length; i++) {
      if (cumDists[i] >= targetDistM) {
        const segLen = cumDists[i] - cumDists[i - 1];
        const frac = segLen > 0 ? (targetDistM - cumDists[i - 1]) / segLen : 0;
        const lat = geom[i - 1][0] + frac * (geom[i][0] - geom[i - 1][0]);
        const lon = geom[i - 1][1] + frac * (geom[i][1] - geom[i - 1][1]);
        return [lat, lon];
      }
    }
    return geom[geom.length - 1];
  }

  async function loadChongqingPlaces() {
    if (chongqingPlacesCache !== null) return chongqingPlacesCache;
    try {
      const res = await fetch('/static/chongqing_core_places_en.json');
      if (!res.ok) {
        chongqingPlacesCache = [];
        return chongqingPlacesCache;
      }
      chongqingPlacesCache = await res.json();
    } catch {
      chongqingPlacesCache = [];
    }
    return chongqingPlacesCache;
  }

  async function updateEnglishMapLabels(facts) {
    clearEnglishMapLabels();
    if (!isEnglishMode() || !facts || !facts.geometry || facts.geometry.length < 2) {
      return;
    }

    const geom = facts.geometry;
    const cumDists = [0];
    let minLat = Infinity, maxLat = -Infinity, minLon = Infinity, maxLon = -Infinity;
    for (let i = 0; i < geom.length; i++) {
      const [lat, lon] = geom[i];
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (i > 0) {
        cumDists.push(cumDists[i - 1] + haversineM(geom[i - 1][0], geom[i - 1][1], lat, lon));
      }
    }

    const placedCoords = [];
    const totalGeomDist = cumDists[cumDists.length - 1] || 1;
    const scaleFactor = facts.distance_m > 0 ? totalGeomDist / facts.distance_m : 1;

    // 1. Permanent small English labels for the route's roads (supports both map_service roads and planner steps)
    const seenRoadNames = new Set();
    let cumRoadM = 0;
    const minRoadSpacingM = Math.max(300, totalGeomDist / 12);
    const roadItems =
      facts.roads && facts.roads.length > 0
        ? facts.roads
        : (facts.steps || []).map((s) => ({
            name: s.name,
            name_en: s.road ? String(s.road).split(' (')[0] : s.name,
            name_source: s.name_source,
            length_m: s.length_m,
          }));
    if (roadItems.length > 0) {
      roadItems.forEach((rd) => {
        const midDist = (cumRoadM + rd.length_m * 0.5) * scaleFactor;
        cumRoadM += rd.length_m;
        if (!rd.name_en || rd.name === '(unnamed road)') return;
        if (seenRoadNames.has(rd.name_en)) return;

        const pt = pointAlongGeometry(geom, cumDists, midDist);
        if (!pt) return;

        // Avoid cluttering road labels directly on top of each other
        const tooClose = placedCoords.some((c) => haversineM(c[0], c[1], pt[0], pt[1]) < minRoadSpacingM);
        if (tooClose) return;

        seenRoadNames.add(rd.name_en);
        placedCoords.push(pt);

        const tagHtml = rd.name_source === 'pinyin' ? '<span class="pinyin-tag">pinyin</span>' : '';
        const tt = L.tooltip({
          permanent: true,
          direction: 'center',
          className: 'en-map-label en-road-label',
        })
          .setLatLng(pt)
          .setContent(`${escapeHtml(rd.name_en)}${tagHtml}`);
        enLabelCandidates.push({ layer: tt, latlng: L.latLng(pt), text: rd.name_en, pinyin: !!tagHtml, anchor: 'center' });
      });
    }

    // 2. Permanent small English labels for places within 300 m of the route
    const allPlaces = await loadChongqingPlaces();
    if (!isEnglishMode() || (lastFacts !== facts && lastTripFacts !== facts)) return;

    const padDeg = 0.004; // ~440 m bounding box pre-filter
    const nearby = [];
    for (let i = 0; i < allPlaces.length; i++) {
      const p = allPlaces[i];
      if (p.lat < minLat - padDeg || p.lat > maxLat + padDeg || p.lon < minLon - padDeg || p.lon > maxLon + padDeg) {
        continue;
      }
      let bestDist = Infinity;
      for (let j = 1; j < geom.length; j++) {
        const d = pointToSegmentDistM(p.lat, p.lon, geom[j - 1][0], geom[j - 1][1], geom[j][0], geom[j][1]);
        if (d < bestDist) bestDist = d;
        if (bestDist <= 50) break;
      }
      if (bestDist <= 300) {
        let priority = 3;
        if (p.kind === 'railway=station') priority = 0;
        else if (String(p.kind).startsWith('tourism') || String(p.kind).startsWith('historic') || String(p.kind).startsWith('leisure')) priority = 1;
        else if (p.source === 'osm') priority = 2;
        nearby.push({ place: p, dist: bestDist, priority });
      }
    }

    nearby.sort((a, b) => a.priority - b.priority || (a.place.source === 'osm' ? 0 : 1) - (b.place.source === 'osm' ? 0 : 1) || a.dist - b.dist);

    const placeCoords = [];
    const seenPlaceNames = new Set();
    const minPlaceSpacingM = Math.max(250, totalGeomDist / 16);
    const maxPlaceLabels = 16;

    for (let i = 0; i < nearby.length && placeCoords.length < maxPlaceLabels; i++) {
      const { place } = nearby[i];
      if (!place.en || seenPlaceNames.has(place.en)) continue;
      const tooClose =
        placeCoords.some((c) => haversineM(c[0], c[1], place.lat, place.lon) < minPlaceSpacingM) ||
        placedCoords.some((c) => haversineM(c[0], c[1], place.lat, place.lon) < 160);
      if (tooClose) continue;

      seenPlaceNames.add(place.en);
      placeCoords.push([place.lat, place.lon]);

      const tagHtml = place.source === 'pinyin' ? '<span class="pinyin-tag">pinyin</span>' : '';
      const dot = L.circleMarker([place.lat, place.lon], {
        radius: 3.5,
        color: '#0f172a',
        weight: 1.5,
        fillColor: '#fbbf24',
        fillOpacity: 0.95,
      })
        .bindTooltip(`${escapeHtml(place.en)}${tagHtml}`, {
          permanent: true,
          direction: 'right',
          offset: [6, 0],
          className: 'en-map-label en-place-label',
        });
      enLabelCandidates.push({ layer: dot, latlng: L.latLng(place.lat, place.lon), text: place.en, pinyin: !!tagHtml, anchor: 'right' });
    }
    layoutEnLabels();
  }

  // Show only the English labels that fit on screen at the current zoom:
  // none when zoomed out, and never on top of each other or of a stop/endpoint marker.
  function layoutEnLabels() {
    enLabelLayers.forEach((l) => map.removeLayer(l));
    enLabelLayers = [];
    if (!enLabelCandidates.length || map.getZoom() < EN_LABEL_MIN_ZOOM) return;
    const size = map.getSize();
    const boxes = [];
    const overlaps = (b) => boxes.some((o) => b.x1 < o.x2 && b.x2 > o.x1 && b.y1 < o.y2 && b.y2 > o.y1);
    // Keep-out boxes around stop and endpoint markers (numbered circles, origin/destination pins)
    map.eachLayer((l) => {
      if (l instanceof L.Marker) {
        const c = map.latLngToContainerPoint(l.getLatLng());
        boxes.push({ x1: c.x - 16, y1: c.y - 16, x2: c.x + 16, y2: c.y + 16 });
      }
    });
    enLabelCandidates.forEach((cand) => {
      const c = map.latLngToContainerPoint(cand.latlng);
      const w = cand.text.length * 6.2 + (cand.pinyin ? 34 : 0) + 14;
      const h = 18;
      const b =
        cand.anchor === 'right'
          ? { x1: c.x - 5, y1: c.y - h / 2, x2: c.x + 6 + w, y2: c.y + h / 2 }
          : { x1: c.x - w / 2, y1: c.y - h / 2, x2: c.x + w / 2, y2: c.y + h / 2 };
      if (b.x2 < 0 || b.y2 < 0 || b.x1 > size.x || b.y1 > size.y) return; // off screen
      if (overlaps(b)) return;
      boxes.push({ x1: b.x1 - 4, y1: b.y1 - 3, x2: b.x2 + 4, y2: b.y2 + 3 });
      cand.layer.addTo(map);
      enLabelLayers.push(cand.layer);
    });
  }

  // Initialize Leaflet Map
  function initMap() {
    map = L.map('map', {
      zoomControl: true,
      preferCanvas: true,
    }).setView([40.75, -73.98], 12);

    tileLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
      maxZoom: 19,
    }).addTo(map);

    map.on('click', onMapClick);
    map.on('zoomend moveend', layoutEnLabels);

    // Ensure Leaflet recalculates size when shown inside a previously hidden tab iframe
    let wasHidden = true;
    const mapEl = document.getElementById('map');
    if (typeof ResizeObserver !== 'undefined' && mapEl) {
      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const { width, height } = entry.contentRect;
          if (width > 0 && height > 0) {
            map.invalidateSize();
            if (wasHidden) {
              wasHidden = false;
              if (currentCityData && !routeLayer) {
                fitCityBounds(currentCityData);
              }
            }
          } else {
            wasHidden = true;
          }
        }
      });
      ro.observe(mapEl);
    }
  }

  // Load cities list from API
  async function loadCities() {
    try {
      const res = await fetch('/api/map/cities');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      allCities = Array.isArray(data) ? data : data.cities || [];

      citySelect.innerHTML = '';
      allCities.forEach((c) => {
        const opt = document.createElement('option');
        opt.value = c.key;
        opt.textContent = `${c.label} (${c.nodes.toLocaleString()} nodes)`;
        citySelect.appendChild(opt);
      });

      if (allCities.length > 0) {
        // Prefer Manhattan if available, else first
        const mCity = allCities.find((c) => c.key === 'manhattan') || allCities[0];
        citySelect.value = mCity.key;
        selectCity(mCity.key);
      }
    } catch (err) {
      showBanner(`Failed to load cities: ${err.message}`, 'error');
    }
  }

  // Fit map view to city bbox or center
  function fitCityBounds(city) {
    if (!city || !map) return;
    if (city.bbox && typeof city.bbox === 'object' && !Array.isArray(city.bbox) &&
        city.bbox.south !== undefined && city.bbox.west !== undefined &&
        city.bbox.north !== undefined && city.bbox.east !== undefined) {
      map.fitBounds([
        [city.bbox.south, city.bbox.west],
        [city.bbox.north, city.bbox.east],
      ], { padding: [20, 20] });
    } else if (Array.isArray(city.bbox) && city.bbox.length === 4) {
      const [south, west, north, east] = city.bbox;
      map.fitBounds([
        [south, west],
        [north, east],
      ], { padding: [20, 20] });
    } else if (Array.isArray(city.center) && city.center.length === 2) {
      map.setView([city.center[0], city.center[1]], 13);
    } else if (city.center && city.center.lat !== undefined) {
      map.setView([city.center.lat, city.center.lon], 13);
    }
  }

  // Switch city and fit bounds
  function selectCity(key) {
    const city = allCities.find((c) => c.key === key);
    if (!city) return;
    currentCityData = city;

    // Show Labels: Local / English toggle only for Chongqing
    if (key === 'chongqing_core') loadChongqingPlaces(); // preload so stop names can show in English
    if (labelsModeGroup) {
      labelsModeGroup.hidden = key !== 'chongqing_core';
    }

    // Reset waypoints and route on city switch
    clearAll(false);
    fitCityBounds(city);
  }

  // Basemap toggle
  function updateBasemap() {
    const val = basemapToggle.value;
    if (val === 'none') {
      if (map.hasLayer(tileLayer)) map.removeLayer(tileLayer);
    } else {
      if (!map.hasLayer(tileLayer)) tileLayer.addTo(map);
    }
  }

  // Autocomplete search
  async function searchSuggestions(inputElem, listElem, targetKey) {
    const q = inputElem.value.trim();
    if (!q || !currentCityData) {
      listElem.hidden = true;
      listElem.innerHTML = '';
      return;
    }

    try {
      const res = await fetch(`/api/map/search?city=${encodeURIComponent(currentCityData.key)}&q=${encodeURIComponent(q)}`);
      if (!res.ok) return;
      const data = await res.json();
      const results = Array.isArray(data) ? data : data.results || [];

      listElem.innerHTML = '';
      if (results.length === 0) {
        listElem.hidden = true;
        return;
      }

      results.forEach((item) => {
        const li = document.createElement('li');
        li.className = 'suggestion-item';
        li.setAttribute('role', 'option');

        let displayName = item.name;
        let showPinyinTag = false;
        if (isEnglishMode() && item.name_en) {
          displayName = formatBilingual(item.name_en, item.name_zh || item.name);
          showPinyinTag = item.name_source === 'pinyin';
        } else if (isChongqing() && item.name_zh) {
          displayName = item.name_zh;
        }

        const nameSpan = document.createElement('span');
        nameSpan.className = 'suggestion-name';
        nameSpan.textContent = displayName;
        if (showPinyinTag) {
          const tag = document.createElement('span');
          tag.className = 'pinyin-tag';
          tag.textContent = 'pinyin';
          nameSpan.appendChild(tag);
        }

        const metaSpan = document.createElement('span');
        metaSpan.className = 'suggestion-meta';
        metaSpan.textContent = `${item.type}${item.kind ? ' • ' + item.kind : ''}`;

        li.appendChild(nameSpan);
        li.appendChild(metaSpan);

        li.addEventListener('click', () => {
          listElem.hidden = true;
          const targetObj = {
            node: item.node,
            lat: item.lat,
            lon: item.lon,
            name: displayName,
            name_zh: item.name_zh || null,
            name_en: item.name_en || null,
            name_source: item.name_source || null,
          };
          if (targetKey === 'trip') {
            inputElem.value = '';
            addTripStop(targetObj);
          } else if (targetKey === 'from') {
            inputElem.value = displayName;
            fromTarget = targetObj;
            updateWaypointMarker('from', item.lat, item.lon, displayName);
          } else {
            inputElem.value = displayName;
            toTarget = targetObj;
            updateWaypointMarker('to', item.lat, item.lon, displayName);
          }
        });

        listElem.appendChild(li);
      });

      listElem.hidden = false;
    } catch {
      // Ignore search errors in autocomplete
    }
  }

  // Update map marker for waypoint
  function updateWaypointMarker(which, lat, lon, label) {
    const iconColor = which === 'from' ? '#34d399' : '#f87171';
    const markerHtml = `<div style="background-color: ${iconColor}; width: 14px; height: 14px; border-radius: 50%; border: 2px solid #ffffff; box-shadow: 0 0 6px rgba(0,0,0,0.6);"></div>`;
    const icon = L.divIcon({
      className: 'custom-div-icon',
      html: markerHtml,
      iconSize: [14, 14],
      iconAnchor: [7, 7],
    });

    if (which === 'from') {
      if (originMarker) map.removeLayer(originMarker);
      originMarker = L.marker([lat, lon], { icon }).addTo(map).bindPopup(`<b>Origin:</b> ${label}`);
    } else {
      if (destMarker) map.removeLayer(destMarker);
      destMarker = L.marker([lat, lon], { icon }).addTo(map).bindPopup(`<b>Destination:</b> ${label}`);
    }
  }

  // Map Click Mode Handling
  function enterMapClickMode(mode) {
    mapClickMode = mode;
    if (mode === 'from') mapClickTargetSpan.textContent = 'origin (From)';
    else if (mode === 'to') mapClickTargetSpan.textContent = 'destination (To)';
    else mapClickTargetSpan.textContent = 'next trip stop';
    mapClickIndicator.hidden = false;
    map.getContainer().style.cursor = 'crosshair';
  }

  function exitMapClickMode() {
    mapClickMode = null;
    mapClickIndicator.hidden = true;
    map.getContainer().style.cursor = '';
  }

  async function onMapClick(e) {
    if (!mapClickMode || !currentCityData) return;

    const lat = e.latlng.lat;
    const lon = e.latlng.lng;
    const targetKey = mapClickMode;
    exitMapClickMode();

    showBanner('Snapping to nearest road node...', 'loading');
    try {
      const res = await fetch(`/api/map/nearest?city=${encodeURIComponent(currentCityData.key)}&lat=${lat}&lon=${lon}`);
      if (!res.ok) throw new Error(`Nearest failed: HTTP ${res.status}`);
      const data = await res.json();
      hideBanner();

      const label = `Map point (${lat.toFixed(4)}, ${lon.toFixed(4)}) • snap ${data.distance_m}m`;
      const targetObj = {
        lat: lat,
        lon: lon,
        name: label,
      };

      if (targetKey === 'trip') {
        addTripStop({
          lat: lat,
          lon: lon,
          snapLat: data.lat,
          snapLon: data.lon,
          name: label,
        });
      } else if (targetKey === 'from') {
        fromTarget = targetObj;
        fromInput.value = label;
        updateWaypointMarker('from', data.lat, data.lon, label);
      } else {
        toTarget = targetObj;
        toInput.value = label;
        updateWaypointMarker('to', data.lat, data.lon, label);
      }
    } catch (err) {
      showBanner(`Map click error: ${err.message}`, 'error');
    }
  }

  // Swap From and To
  function swapWaypoints() {
    const tempTarget = fromTarget;
    fromTarget = toTarget;
    toTarget = tempTarget;

    const tempVal = fromInput.value;
    fromInput.value = toInput.value;
    toInput.value = tempVal;

    if (fromTarget) {
      updateWaypointMarker('from', fromTarget.lat, fromTarget.lon, fromTarget.name);
    } else if (originMarker) {
      map.removeLayer(originMarker);
      originMarker = null;
    }

    if (toTarget) {
      updateWaypointMarker('to', toTarget.lat, toTarget.lon, toTarget.name);
    } else if (destMarker) {
      map.removeLayer(destMarker);
      destMarker = null;
    }
  }

  function clearTripLayers() {
    tripLayers.forEach((layer) => map.removeLayer(layer));
    tripLayers = [];
  }

  function clearTripPreviewMarkers() {
    tripPreviewMarkers.forEach((m) => map.removeLayer(m));
    tripPreviewMarkers = [];
  }

  function formatTripStopDisplay(stop) {
    if (isEnglishMode() && stop.name_en) {
      return formatBilingual(stop.name_en, stop.name_zh || stop.name);
    }
    if (isChongqing() && stop.name_zh) {
      return stop.name_zh;
    }
    return formatPlannerLabel(stop.name);
  }

  function renderTripPreviewMarkers() {
    clearTripPreviewMarkers();
    if (lastTripFacts) return; // Don't overlap planned trip numbered markers
    tripStops.forEach((stop, idx) => {
      const lat = stop.snapLat !== undefined ? stop.snapLat : stop.lat;
      const lon = stop.snapLon !== undefined ? stop.snapLon : stop.lon;
      if (lat === undefined || lon === undefined) return;
      const isStart = idx === 0;
      const icon = L.divIcon({
        className: 'trip-stop-marker-icon',
        html: `<div class="trip-marker-circle${isStart ? ' is-start' : ''}">${idx + 1}</div>`,
        iconSize: [24, 24],
        iconAnchor: [12, 12],
      });
      const label = formatTripStopDisplay(stop);
      const marker = L.marker([lat, lon], { icon })
        .addTo(map)
        .bindPopup(`<b>${isStart ? 'Start' : 'Stop ' + (idx + 1)}:</b> ${escapeHtml(label)}`);
      tripPreviewMarkers.push(marker);
    });
  }

  let dragSrcIndex = null;

  function renderTripStopsList() {
    if (!tripStopsList) return;
    tripStopsList.innerHTML = '';
    if (tripStopsEmpty) {
      tripStopsEmpty.hidden = tripStops.length > 0;
    }

    tripStops.forEach((stop, idx) => {
      const li = document.createElement('li');
      li.className = 'trip-stop-row';
      li.draggable = true;
      li.dataset.index = String(idx);

      const handle = document.createElement('span');
      handle.className = 'trip-drag-handle';
      handle.textContent = '☰';
      handle.title = 'Drag to reorder';

      const badge = document.createElement('span');
      badge.className = idx === 0 ? 'trip-stop-badge is-start' : 'trip-stop-badge';
      badge.textContent = idx === 0 ? 'Start' : String(idx + 1);

      const nameSpan = document.createElement('span');
      nameSpan.className = 'trip-stop-name';
      const disp = formatTripStopDisplay(stop);
      nameSpan.textContent = disp;
      nameSpan.title = disp;
      if (isEnglishMode() && stop.name_source === 'pinyin') {
        const tag = document.createElement('span');
        tag.className = 'pinyin-tag';
        tag.textContent = 'pinyin';
        nameSpan.appendChild(tag);
      }

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'trip-stop-remove';
      removeBtn.setAttribute('aria-label', `Remove stop ${disp}`);
      removeBtn.innerHTML = '&times;';
      removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        tripStops.splice(idx, 1);
        renderTripStopsList();
        renderTripPreviewMarkers();
      });

      // Drag-and-drop reordering
      li.addEventListener('dragstart', (e) => {
        dragSrcIndex = idx;
        li.classList.add('dragging');
        if (e.dataTransfer) {
          e.dataTransfer.effectAllowed = 'move';
          e.dataTransfer.setData('text/plain', String(idx));
        }
      });
      li.addEventListener('dragover', (e) => {
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
        li.classList.add('drag-over');
      });
      li.addEventListener('dragleave', () => {
        li.classList.remove('drag-over');
      });
      li.addEventListener('drop', (e) => {
        e.preventDefault();
        li.classList.remove('drag-over');
        if (dragSrcIndex === null || dragSrcIndex === idx) return;
        const [moved] = tripStops.splice(dragSrcIndex, 1);
        tripStops.splice(idx, 0, moved);
        dragSrcIndex = null;
        renderTripStopsList();
        renderTripPreviewMarkers();
      });
      li.addEventListener('dragend', () => {
        dragSrcIndex = null;
        li.classList.remove('dragging');
        tripStopsList.querySelectorAll('.drag-over').forEach((el) => el.classList.remove('drag-over'));
      });

      li.appendChild(handle);
      li.appendChild(badge);
      li.appendChild(nameSpan);
      li.appendChild(removeBtn);
      tripStopsList.appendChild(li);
    });
  }

  function addTripStop(stopObj) {
    tripStops.push(stopObj);
    renderTripStopsList();
    renderTripPreviewMarkers();
  }

  // Clear all
  function clearAll(resetCity = false) {
    fromTarget = null;
    toTarget = null;
    fromInput.value = '';
    toInput.value = '';
    fromSuggestions.hidden = true;
    toSuggestions.hidden = true;
    if (tripStopInput) tripStopInput.value = '';
    if (tripStopSuggestions) tripStopSuggestions.hidden = true;
    tripStops = [];
    renderTripStopsList();
    clearTripPreviewMarkers();
    clearTripLayers();
    exitMapClickMode();
    hideBanner();

    if (originMarker) {
      map.removeLayer(originMarker);
      originMarker = null;
    }
    if (destMarker) {
      map.removeLayer(destMarker);
      destMarker = null;
    }
    if (routeLayer) {
      map.removeLayer(routeLayer);
      routeLayer = null;
    }
    altRouteLayers.forEach((layer) => map.removeLayer(layer));
    altRouteLayers = [];
    clearEnglishMapLabels();
    lastFacts = null;
    lastTripFacts = null;

    resultsSection.hidden = true;
    if (tripResultsSection) tripResultsSection.hidden = true;
    if (askResult) askResult.hidden = true;
    if (resetCity && currentCityData) {
      selectCity(currentCityData.key);
    }
  }

  // Calculate and display route
  async function computeRoute() {
    hideBanner();
    if (!currentCityData) {
      showBanner('Please select a city first.', 'error');
      return;
    }

    if (!fromTarget && !fromInput.value.trim()) {
      showBanner('Please provide an Origin (From).', 'error');
      fromInput.focus();
      return;
    }
    if (!toTarget && !toInput.value.trim()) {
      showBanner('Please provide a Destination (To).', 'error');
      toInput.focus();
      return;
    }

    // Resolve From
    let fromPayload = null;
    if (fromTarget && fromTarget.node !== undefined) {
      fromPayload = { node: fromTarget.node };
    } else if (fromTarget && fromTarget.lat !== undefined && fromTarget.lon !== undefined) {
      fromPayload = { lat: fromTarget.lat, lon: fromTarget.lon };
    } else {
      // Fallback search first result
      const searchRes = await fetch(`/api/map/search?city=${encodeURIComponent(currentCityData.key)}&q=${encodeURIComponent(fromInput.value.trim())}`);
      const data = await searchRes.json();
      const list = Array.isArray(data) ? data : data.results || [];
      if (list.length > 0) {
        fromTarget = { node: list[0].node, lat: list[0].lat, lon: list[0].lon, name: list[0].name };
        fromPayload = { node: list[0].node };
      } else {
        const typed = fromInput.value.trim();
        const sug = await fetchDidYouMean(typed);
        showDidYouMeanBanner(`Could not find origin "${typed}". Use suggestions or Map Click.`, sug, (s) => {
          fromInput.value = plainName(s.name);
          fromTarget = null;
          computeRoute();
        });
        return;
      }
    }

    // Resolve To
    let toPayload = null;
    if (toTarget && toTarget.node !== undefined) {
      toPayload = { node: toTarget.node };
    } else if (toTarget && toTarget.lat !== undefined && toTarget.lon !== undefined) {
      toPayload = { lat: toTarget.lat, lon: toTarget.lon };
    } else {
      const searchRes = await fetch(`/api/map/search?city=${encodeURIComponent(currentCityData.key)}&q=${encodeURIComponent(toInput.value.trim())}`);
      const data = await searchRes.json();
      const list = Array.isArray(data) ? data : data.results || [];
      if (list.length > 0) {
        toTarget = { node: list[0].node, lat: list[0].lat, lon: list[0].lon, name: list[0].name };
        toPayload = { node: list[0].node };
      } else {
        const typed = toInput.value.trim();
        const sug = await fetchDidYouMean(typed);
        showDidYouMeanBanner(`Could not find destination "${typed}". Use suggestions or Map Click.`, sug, (s) => {
          toInput.value = plainName(s.name);
          toTarget = null;
          computeRoute();
        });
        return;
      }
    }

    const payload = {
      city: currentCityData.key,
      from: fromPayload,
      to: toPayload,
      weight: weightSelect.value,
      method: methodSelect.value,
      alternatives: parseInt(altSelect.value, 10),
    };

    routeBtn.disabled = true;
    showBanner('Computing route...', 'loading');

    try {
      const res = await fetch('/api/map/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const facts = await res.json();
      if (!res.ok) {
        throw new Error(facts.error || `HTTP ${res.status}`);
      }

      hideBanner();
      renderRouteResults(facts);
    } catch (err) {
      showBanner(`Routing error: ${err.message}`, 'error');
    } finally {
      routeBtn.disabled = false;
    }
  }

  // Render turn-by-turn roads list (respects Local / English label mode; supports map_service roads and planner steps)
  function renderRoadsList(facts) {
    roadsList.innerHTML = '';
    if (!facts) return;

    const roadItems =
      facts.roads && facts.roads.length > 0
        ? facts.roads
        : (facts.steps || []).map((s) => ({
            name: s.name,
            name_en: s.road ? String(s.road).split(' (')[0] : s.name,
            name_source: s.name_source,
            length_m: s.length_m,
          }));
    if (roadItems.length === 0) return;

    roadItems.forEach((rd) => {
      const li = document.createElement('li');
      li.className = 'road-item';

      const wrap = document.createElement('span');
      wrap.className = 'road-name-wrap';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'road-name';

      let displayRoad = rd.name;
      let showPinyin = false;
      if (isEnglishMode() && rd.name_en && rd.name !== '(unnamed road)') {
        displayRoad = formatBilingual(rd.name_en, rd.name);
        showPinyin = rd.name_source === 'pinyin';
      }
      nameSpan.textContent = displayRoad;
      nameSpan.title = displayRoad;
      wrap.appendChild(nameSpan);

      if (showPinyin) {
        const tag = document.createElement('span');
        tag.className = 'pinyin-tag';
        tag.textContent = 'pinyin';
        wrap.appendChild(tag);
      }

      const lenSpan = document.createElement('span');
      lenSpan.className = 'road-length';
      lenSpan.textContent = rd.length_m >= 1000 ? `${(rd.length_m / 1000).toFixed(2)} km` : `${Math.round(rd.length_m)} m`;

      li.appendChild(wrap);
      li.appendChild(lenSpan);
      roadsList.appendChild(li);
    });
  }

  // Render Route Results on Map & Panel
  function renderRouteResults(facts) {
    lastFacts = facts;
    lastTripFacts = null;
    if (tripResultsSection) tripResultsSection.hidden = true;
    clearTripLayers();
    clearTripPreviewMarkers();

    // Clear previous layers
    if (routeLayer) map.removeLayer(routeLayer);
    altRouteLayers.forEach((l) => map.removeLayer(l));
    altRouteLayers = [];
    clearEnglishMapLabels();

    // Ensure markers exist
    if (facts.origin) {
      const origLabel =
        isEnglishMode() && facts.origin.name_en
          ? facts.origin.name_en
          : facts.origin.label
            ? formatPlannerLabel(facts.origin.label)
            : fromTarget
              ? fromTarget.name
              : 'Origin';
      updateWaypointMarker('from', facts.origin.lat, facts.origin.lon, origLabel);
    }
    if (facts.destination) {
      const destLabel =
        isEnglishMode() && facts.destination.name_en
          ? facts.destination.name_en
          : facts.destination.label
            ? formatPlannerLabel(facts.destination.label)
            : toTarget
              ? toTarget.name
              : 'Destination';
      updateWaypointMarker('to', facts.destination.lat, facts.destination.lon, destLabel);
    }

    const bounds = L.latLngBounds();

    // 1. Draw alternative routes underneath the main route with a wider, semi-transparent dashed line
    if (facts.alternatives && facts.alternatives.length > 0) {
      facts.alternatives.forEach((alt, idx) => {
        if (alt.geometry && alt.geometry.length > 0) {
          const altPoly = L.polyline(alt.geometry, {
            color: '#9333ea',
            weight: 10,
            opacity: 0.48,
            dashArray: '10, 10',
            lineCap: 'butt',
          }).addTo(map);

          altPoly.bindPopup(`<b>Alternative #${idx + 1}</b><br>Distance: ${(alt.distance_m / 1000).toFixed(2)} km<br>Time: ${(alt.travel_time_s / 60).toFixed(1)} min`);
          altRouteLayers.push(altPoly);
          bounds.extend(altPoly.getBounds());
        }
      });
    }

    // 2. Draw primary route on top (crisp solid cyan/blue)
    if (facts.geometry && facts.geometry.length > 0) {
      routeLayer = L.polyline(facts.geometry, {
        color: '#0284c7',
        weight: 4,
        opacity: 0.98,
      }).addTo(map);

      routeLayer.bindPopup(`<b>Primary Route</b><br>Distance: ${(facts.distance_m / 1000).toFixed(2)} km<br>Time: ${(facts.travel_time_s / 60).toFixed(1)} min`);
      bounds.extend(routeLayer.getBounds());
    }

    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [40, 40] });
    }

    // 3. Populate Results Panel
    resDistance.textContent = `${(facts.distance_m / 1000).toFixed(2)} km`;
    resTime.textContent = `${(facts.travel_time_s / 60).toFixed(1)} min`;
    resMethod.textContent = facts.method_used.toUpperCase();
    resReason.textContent = facts.method_reason || 'N/A';
    resCompute.textContent = `${facts.compute_ms} ms`;
    resSettled.textContent = facts.nodes_settled !== null && facts.nodes_settled !== undefined ? facts.nodes_settled.toLocaleString() : 'N/A';

    // Warnings
    warningsContainer.innerHTML = '';
    if (facts.warnings && facts.warnings.length > 0) {
      facts.warnings.forEach((warn) => {
        const div = document.createElement('div');
        div.className = 'warning-item';
        div.textContent = `⚠ ${warn}`;
        warningsContainer.appendChild(div);
      });
      warningsContainer.hidden = false;
    } else {
      warningsContainer.hidden = true;
    }

    // Alternatives Summary
    alternativesList.innerHTML = '';
    if (facts.alternatives && facts.alternatives.length > 0) {
      facts.alternatives.forEach((alt, idx) => {
        const li = document.createElement('li');
        li.textContent = `Alt #${idx + 1}: ${(alt.distance_m / 1000).toFixed(2)} km • ${(alt.travel_time_s / 60).toFixed(1)} min`;
        alternativesList.appendChild(li);
      });
      alternativesSummary.hidden = false;
    } else {
      alternativesSummary.hidden = true;
    }

    // Turn-by-turn road list
    renderRoadsList(facts);

    // Draw English map labels if Chongqing English mode is active
    updateEnglishMapLabels(facts);

    resultsSection.hidden = false;
  }

  // Split full trip geometry into per-leg polylines & stop vertices using cumulative distance
  function splitTripGeometry(facts) {
    const geom = facts.geometry || [];
    const legs = facts.legs || [];
    if (geom.length < 2 || legs.length === 0) {
      return { legGeoms: [], stopCoords: [] };
    }

    const cum = [0];
    for (let i = 1; i < geom.length; i++) {
      cum.push(cum[i - 1] + haversineM(geom[i - 1][0], geom[i - 1][1], geom[i][0], geom[i][1]));
    }
    const totalGeomM = cum[cum.length - 1] || 1;
    const totalFactsM = legs.reduce((acc, l) => acc + (l.distance_m || 0), 0) || totalGeomM;
    const scale = totalGeomM / totalFactsM;

    const boundaryIndices = [0];
    let accM = 0;
    for (let li = 0; li < legs.length; li++) {
      accM += (legs[li].distance_m || 0) * scale;
      if (li === legs.length - 1) {
        boundaryIndices.push(geom.length - 1);
      } else {
        let bestIdx = boundaryIndices[boundaryIndices.length - 1];
        let bestErr = Infinity;
        for (let k = bestIdx; k < geom.length; k++) {
          const err = Math.abs(cum[k] - accM);
          if (err < bestErr) {
            bestErr = err;
            bestIdx = k;
          } else if (cum[k] > accM && err > bestErr) {
            break;
          }
        }
        boundaryIndices.push(bestIdx);
      }
    }

    const legGeoms = [];
    for (let li = 0; li < legs.length; li++) {
      const startI = boundaryIndices[li];
      const endI = boundaryIndices[li + 1];
      const slice = geom.slice(startI, Math.max(startI + 2, endI + 1));
      legGeoms.push(slice);
    }

    const stopCoords = boundaryIndices.map((idx) => geom[idx]);
    return { legGeoms, stopCoords };
  }

  function renderTripResultsPanel(facts) {
    if (!facts || !tripResultsSection) return;

    const distKm = facts.distance_km !== undefined ? facts.distance_km : (facts.distance_m || 0) / 1000;
    const timeMin = facts.travel_time_min !== undefined ? facts.travel_time_min : (facts.travel_time_s || 0) / 60;
    tripResDistance.textContent = `${Number(distKm).toFixed(2)} km`;
    tripResTime.textContent = `${Number(timeMin).toFixed(1)} min`;

    const saving = Number(facts.saving_vs_given_order_pct || 0);
    if (saving > 0 && !facts.keep_order) {
      tripResSaving.textContent = `${saving.toFixed(1)}% saved`;
      tripSavingRow.hidden = false;
    } else {
      tripSavingRow.hidden = true;
    }

    if (facts.keep_order) {
      tripResOptimality.textContent = 'order as given';
    } else if (facts.order_proven_optimal) {
      tripResOptimality.textContent = `order proven best (${facts.solver || 'held_karp'})`;
    } else {
      tripResOptimality.textContent = `best found (${facts.solver || 'heuristic'})`;
    }

    // Visiting order
    tripOrderList.innerHTML = '';
    (facts.stops_in_order || []).forEach((stopLabel) => {
      const li = document.createElement('li');
      li.textContent = formatPlannerLabel(stopLabel);
      tripOrderList.appendChild(li);
    });

    // Warnings
    tripWarningsContainer.innerHTML = '';
    if (facts.warnings && facts.warnings.length > 0) {
      facts.warnings.forEach((w) => {
        const div = document.createElement('div');
        div.className = 'warning-item';
        div.textContent = `⚠ ${w}`;
        tripWarningsContainer.appendChild(div);
      });
      tripWarningsContainer.hidden = false;
    } else {
      tripWarningsContainer.hidden = true;
    }

    // Legs list (with matching colour swatch + main roads)
    tripLegsList.innerHTML = '';
    (facts.legs || []).forEach((leg, idx) => {
      const color = LEG_COLORS[idx % LEG_COLORS.length];
      const li = document.createElement('li');
      li.className = 'trip-leg-item';

      const header = document.createElement('div');
      header.className = 'trip-leg-header';

      const swatch = document.createElement('span');
      swatch.className = 'trip-leg-swatch';
      swatch.style.backgroundColor = color;

      const title = document.createElement('span');
      title.textContent = `${idx + 1}. ${formatPlannerLabel(leg.from)} → ${formatPlannerLabel(leg.to)}`;

      header.appendChild(swatch);
      header.appendChild(title);

      const metrics = document.createElement('div');
      metrics.className = 'trip-leg-metrics';
      metrics.textContent = `${Number(leg.distance_km).toFixed(2)} km • ${Number(leg.travel_time_min).toFixed(1)} min`;

      li.appendChild(header);
      li.appendChild(metrics);

      if (leg.main_roads && leg.main_roads.length > 0) {
        const roadsDiv = document.createElement('div');
        roadsDiv.className = 'trip-leg-roads';
        const roadNames = leg.main_roads.map((r) => formatPlannerLabel(r.road)).join(', ');
        roadsDiv.textContent = `via ${roadNames}`;
        li.appendChild(roadsDiv);
      }

      tripLegsList.appendChild(li);
    });

    tripResultsSection.hidden = false;
  }

  function renderTripResults(facts) {
    lastTripFacts = facts;
    lastFacts = null;
    resultsSection.hidden = true;

    // Clear previous map layers
    if (originMarker) { map.removeLayer(originMarker); originMarker = null; }
    if (destMarker) { map.removeLayer(destMarker); destMarker = null; }
    if (routeLayer) { map.removeLayer(routeLayer); routeLayer = null; }
    altRouteLayers.forEach((l) => map.removeLayer(l));
    altRouteLayers = [];
    clearTripLayers();
    clearTripPreviewMarkers();
    clearEnglishMapLabels();

    const bounds = L.latLngBounds();
    const { legGeoms, stopCoords } = splitTripGeometry(facts);

    // 1. Draw each leg in its own colour
    legGeoms.forEach((pts, idx) => {
      if (!pts || pts.length < 2) return;
      const leg = facts.legs[idx];
      const color = LEG_COLORS[idx % LEG_COLORS.length];
      const poly = L.polyline(pts, {
        color,
        weight: 5,
        opacity: 0.92,
      }).addTo(map);
      poly.bindPopup(
        `<b>Leg ${idx + 1}:</b> ${escapeHtml(formatPlannerLabel(leg.from))} → ${escapeHtml(formatPlannerLabel(leg.to))}<br>` +
          `${Number(leg.distance_km).toFixed(2)} km • ${Number(leg.travel_time_min).toFixed(1)} min`
      );
      tripLayers.push(poly);
      bounds.extend(poly.getBounds());
    });

    // 2. Draw numbered markers in visiting order
    const stopsInOrder = facts.stops_in_order || [];
    const isReturnLoop =
      facts.mode === 'return' &&
      stopsInOrder.length > 1 &&
      stopsInOrder[0] === stopsInOrder[stopsInOrder.length - 1];
    const markerCount = isReturnLoop ? stopsInOrder.length - 1 : stopsInOrder.length;

    for (let i = 0; i < markerCount; i++) {
      const coord = stopCoords[i];
      if (!coord) continue;
      const isStart = i === 0;
      const borderColor = isStart ? '#ffffff' : LEG_COLORS[(i - 1) % LEG_COLORS.length];
      const icon = L.divIcon({
        className: 'trip-stop-marker-icon',
        html: `<div class="trip-marker-circle${isStart ? ' is-start' : ''}" style="border-color: ${borderColor};">${i + 1}</div>`,
        iconSize: [24, 24],
        iconAnchor: [12, 12],
      });
      const label = formatPlannerLabel(stopsInOrder[i]);
      const roleNote = isStart ? (isReturnLoop ? 'Start & Return' : 'Start') : `Stop ${i + 1}`;
      const m = L.marker(coord, { icon, zIndexOffset: 500 + (markerCount - i) })
        .addTo(map)
        .bindPopup(`<b>${roleNote} (#${i + 1}):</b> ${escapeHtml(label)}`);
      tripLayers.push(m);
      bounds.extend(coord);
    }

    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [40, 40] });
    }

    renderTripResultsPanel(facts);
    updateEnglishMapLabels(facts);
  }

  async function computeTrip() {
    hideBanner();
    if (!currentCityData) {
      showBanner('Please select a city first.', 'error');
      return;
    }

    // If user typed something into the stop box without clicking a suggestion, add it directly
    if (tripStopInput && tripStopInput.value.trim()) {
      const typed = tripStopInput.value.trim();
      tripStopInput.value = '';
      if (tripStopSuggestions) tripStopSuggestions.hidden = true;
      addTripStop({ name: typed });
    }

    if (tripStops.length < 2) {
      showBanner('Please add at least 2 stops for a multi-stop trip.', 'error');
      if (tripStopInput) tripStopInput.focus();
      return;
    }

    const stopsPayload = tripStops.map((s) => {
      if (s.node !== undefined && s.node !== null) {
        return { node: s.node, label: s.name };
      }
      if (s.lat !== undefined && s.lon !== undefined) {
        return { lat: s.lat, lon: s.lon, label: s.name };
      }
      return s.name;
    });

    const payload = {
      city: currentCityData.key,
      stops: stopsPayload,
      weight: weightSelect.value,
      mode: tripModeSelect ? tripModeSelect.value : 'open',
      keep_order: tripKeepOrder ? tripKeepOrder.checked : false,
    };

    routeBtn.disabled = true;
    showBanner('Planning multi-stop trip...', 'loading');

    try {
      const res = await fetch('/api/map/trip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        let msg = data.error || `HTTP ${res.status}`;
        const sugs = data.suggestions || [];
        const didYouMean = sugs.filter((s) => s.for);
        const nearby = sugs.filter((s) => !s.for);
        if (nearby.length > 0) {
          msg += ` — Nearby: ${nearby.map((s) => `${s.name} (${s.distance_m} m)`).join(', ')}`;
        }
        if (didYouMean.length > 0) {
          showDidYouMeanBanner(`Trip error: ${msg}`, didYouMean, (s) => {
            const stop = tripStops.find((t) => String(t.name).trim().toLowerCase() === String(s.for).trim().toLowerCase());
            if (stop) {
              stop.name = plainName(s.name);
              delete stop.node;
              delete stop.lat;
              delete stop.lon;
              renderTripStopsList();
              computeTrip();
            }
          });
          return;
        }
        throw new Error(msg);
      }

      hideBanner();
      renderTripResults(data);
    } catch (err) {
      showBanner(`Trip error: ${err.message}`, 'error');
    } finally {
      routeBtn.disabled = false;
    }
  }

  function syncCityWithoutClearing(cityKey) {
    if (!cityKey || (currentCityData && currentCityData.key === cityKey)) return;
    const city = allCities.find((c) => c.key === cityKey);
    if (!city) return;
    currentCityData = city;
    citySelect.value = city.key;
    if (labelsModeGroup) {
      labelsModeGroup.hidden = city.key !== 'chongqing_core';
    }
  }

  // Ask results fill in the form below, so the trip can be adjusted and planned again without a model.
  function fillFormFromFacts(facts) {
    if (facts.weight && weightSelect) weightSelect.value = facts.weight;
    if (facts.trip) {
      setPlannerMode('trip');
      const pts = facts.stop_points || (facts.stops_given || []).map((label) => ({ label }));
      tripStops = pts.map((p) => {
        const stop = { name: p.label };
        if (p.node !== undefined) stop.node = p.node;
        if (p.lat !== undefined) {
          stop.lat = p.lat;
          stop.lon = p.lon;
        }
        return stop;
      });
      if (tripModeSelect && facts.mode) tripModeSelect.value = facts.mode;
      if (tripKeepOrder) tripKeepOrder.checked = !!facts.keep_order;
      renderTripStopsList();
    } else {
      setPlannerMode('route');
      const o = facts.origin || {};
      const d = facts.destination || {};
      if (o.node !== undefined) {
        fromTarget = { node: o.node, lat: o.lat, lon: o.lon, name: formatPlannerLabel(o.label) };
        fromInput.value = fromTarget.name;
      }
      if (d.node !== undefined) {
        toTarget = { node: d.node, lat: d.lat, lon: d.lon, name: formatPlannerLabel(d.label) };
        toInput.value = toTarget.name;
      }
    }
  }

  const ASK_EXAMPLES = {
    manhattan: [
      'From Washington Square Park via Union Square and Bryant Park to Times Square in Manhattan',
      'Shortest way from Grand Central Terminal to the Empire State Building',
    ],
    chongqing_core: [
      'Start from Ciqikou, visit Chaotianmen, Hong Ya Dong and last stop Guanyinqiao in Chongqing',
      'Fastest way from 磁器口 to 洪崖洞 in Chongqing',
    ],
    pune_central: ['From Swargate to Shreemant Dagdusheth Halwai Ganpati Mandir in Pune'],
    sugar_land: ['From Sugar Land Town Hall to Costco in Sugar Land, and back'],
  };

  function renderAskExamples(container, title) {
    const key = currentCityData ? currentCityData.key : 'manhattan';
    const list = ASK_EXAMPLES[key] || ASK_EXAMPLES.manhattan;
    const box = document.createElement('div');
    box.className = 'ask-examples';
    const t = document.createElement('div');
    t.textContent = title;
    box.appendChild(t);
    list.forEach((ex) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ask-chip';
      b.textContent = ex;
      b.addEventListener('click', () => {
        askInput.value = ex;
        submitAsk();
      });
      box.appendChild(b);
    });
    container.appendChild(box);
  }

  // A suggestion button puts the suggested name in place of what was typed and asks again.
  function renderAskSuggestions(suggestions, text) {
    const box = document.createElement('div');
    box.className = 'ask-suggestions';
    const didYouMean = suggestions.filter((s) => s.for);
    const nearby = suggestions.filter((s) => !s.for);
    if (didYouMean.length) {
      const t = document.createElement('div');
      t.textContent = 'Did you mean:';
      box.appendChild(t);
      didYouMean.slice(0, 5).forEach((s) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'ask-chip';
        b.textContent = s.name;
        b.title = `Use this instead of "${s.for}"`;
        b.addEventListener('click', () => {
          // "Guanyinqiao (观音桥)" -> "Guanyinqiao"; the planner finds either form
          const plain = String(s.name).replace(/\s+\([^()]*[\u3400-\u9fff][^()]*\)$/, '');
          const i = text.toLowerCase().indexOf(String(s.for).toLowerCase());
          askInput.value = i >= 0 ? text.slice(0, i) + plain + text.slice(i + s.for.length) : text;
          if (i >= 0) submitAsk();
          else askInput.focus();
        });
        box.appendChild(b);
      });
    }
    if (nearby.length) {
      const t = document.createElement('div');
      t.textContent =
        'Nearby: ' + nearby.map((s) => `${s.name}${s.distance_m !== undefined ? ` (${s.distance_m} m)` : ''}`).join(', ');
      box.appendChild(t);
    }
    askErrors.appendChild(box);
  }

  async function submitAsk() {
    if (!askInput || !askBtn) return;
    const text = askInput.value.trim();
    if (!text) {
      askResult.hidden = false;
      askExplanation.hidden = true;
      askMeta.innerHTML = '';
      askErrors.innerHTML = '';
      renderAskExamples(askErrors, 'Type a sentence naming the places, or try one of these:');
      askErrors.hidden = false;
      askInput.focus();
      return;
    }

    const selectedOpt = askModelSelect.options[askModelSelect.selectedIndex];
    const model = askModelSelect.value;
    const apiBase = (selectedOpt && selectedOpt.dataset && selectedOpt.dataset.apiBase) || '';

    askBtn.disabled = true;
    hideBanner();
    showBanner(model ? 'Asking model & checking route...' : 'Parsing request with rules...', 'loading');

    try {
      const res = await fetch('/api/map/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          city: currentCityData ? currentCityData.key : '',
          text,
          model,
          api_base: apiBase,
        }),
      });
      const record = await res.json();
      hideBanner();

      askResult.hidden = false;
      askErrors.hidden = true;
      askErrors.innerHTML = '';
      askMeta.innerHTML = '';

      if (record.ok) {
        askExplanation.textContent = record.explanation || '';
        askExplanation.hidden = false;

        const readBy = record.parsed_by || 'rules';
        const rawExplained = record.explained_by || 'template';
        const explainedBy = rawExplained === 'model-retry' ? 'model after retry' : rawExplained;
        const ver = record.verification || {};
        const checkedN = ver.numbers_checked !== undefined ? ver.numbers_checked : 0;
        const checkedStatus = ver.ok ? 'verified' : 'not verified';

        const metaLines = [
          `read by: ${readBy}`,
          `explained by: ${explainedBy}`,
          `checked: ${checkedN} numbers, ${checkedStatus}`,
        ];
        metaLines.forEach((line) => {
          const div = document.createElement('div');
          div.textContent = line;
          askMeta.appendChild(div);
        });

        if (record.facts) {
          syncCityWithoutClearing(record.facts.city);
          fillFormFromFacts(record.facts);
          if (record.facts.trip) {
            renderTripResults(record.facts);
          } else {
            renderRouteResults(record.facts);
          }
        }
      } else {
        askExplanation.textContent = '';
        askExplanation.hidden = true;

        const probs =
          record.problems && record.problems.length > 0
            ? record.problems
            : [record.error || 'Could not plan this request.'];

        const title = document.createElement('strong');
        title.textContent = 'Could not plan request:';
        askErrors.appendChild(title);

        const ul = document.createElement('ul');
        probs.forEach((p) => {
          const li = document.createElement('li');
          li.textContent = p;
          ul.appendChild(li);
        });
        askErrors.appendChild(ul);

        if (record.suggestions && record.suggestions.length > 0) {
          renderAskSuggestions(record.suggestions, text);
        }
        const req = record.request || {};
        if (!req.origin && !(req.stops && req.stops.length) && !req.destination) {
          renderAskExamples(askErrors, 'Name the places in your sentence, for example:');
        }

        askErrors.hidden = false;
      }
    } catch (err) {
      hideBanner();
      askResult.hidden = false;
      askExplanation.hidden = true;
      askMeta.innerHTML = '';
      askErrors.innerHTML = `<strong>Request failed:</strong> ${escapeHtml(err.message)}`;
      askErrors.hidden = false;
    } finally {
      askBtn.disabled = false;
    }
  }

  // Event Listeners
  function setupEventListeners() {
    citySelect.addEventListener('change', () => selectCity(citySelect.value));
    basemapToggle.addEventListener('change', updateBasemap);

    // Ask box listeners
    if (askBtn) askBtn.addEventListener('click', submitAsk);
    if (askInput) {
      askInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          submitAsk();
        }
      });
    }

    // Mode toggle listeners
    if (modeRouteBtn) modeRouteBtn.addEventListener('click', () => setPlannerMode('route'));
    if (modeTripBtn) modeTripBtn.addEventListener('click', () => setPlannerMode('trip'));

    // Search debouncing
    const debouncedFromSearch = debounce(() => searchSuggestions(fromInput, fromSuggestions, 'from'), 250);
    const debouncedToSearch = debounce(() => searchSuggestions(toInput, toSuggestions, 'to'), 250);
    const debouncedTripSearch = debounce(() => searchSuggestions(tripStopInput, tripStopSuggestions, 'trip'), 250);

    fromInput.addEventListener('input', () => {
      fromTarget = null;
      debouncedFromSearch();
    });
    toInput.addEventListener('input', () => {
      toTarget = null;
      debouncedToSearch();
    });
    if (tripStopInput) {
      tripStopInput.addEventListener('input', () => {
        debouncedTripSearch();
      });
    }

    // Keyboard navigation for autocomplete lists
    function attachListKeyboard(inputElem, listElem, onEmptyEnter) {
      inputElem.addEventListener('keydown', (e) => {
        const items = Array.from(listElem.querySelectorAll('.suggestion-item'));
        if (listElem.hidden || items.length === 0) {
          if (e.key === 'Enter') {
            e.preventDefault();
            onEmptyEnter();
          }
          return;
        }
        const activeIdx = items.findIndex((el) => el.classList.contains('active'));
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          const nextIdx = activeIdx < items.length - 1 ? activeIdx + 1 : 0;
          items.forEach((el, i) => el.classList.toggle('active', i === nextIdx));
          items[nextIdx].scrollIntoView({ block: 'nearest' });
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          const prevIdx = activeIdx > 0 ? activeIdx - 1 : items.length - 1;
          items.forEach((el, i) => el.classList.toggle('active', i === prevIdx));
          items[prevIdx].scrollIntoView({ block: 'nearest' });
        } else if (e.key === 'Enter') {
          e.preventDefault();
          const chosen = activeIdx >= 0 ? items[activeIdx] : items[0];
          if (chosen) chosen.click();
        } else if (e.key === 'Escape') {
          listElem.hidden = true;
        }
      });
    }

    attachListKeyboard(fromInput, fromSuggestions, computeRoute);
    attachListKeyboard(toInput, toSuggestions, computeRoute);
    if (tripStopInput && tripStopSuggestions) {
      attachListKeyboard(tripStopInput, tripStopSuggestions, () => {
        const val = tripStopInput.value.trim();
        if (val) {
          tripStopInput.value = '';
          addTripStop({ name: val });
        } else {
          computeTrip();
        }
      });
    }

    // Close suggestions on outside click
    document.addEventListener('click', (e) => {
      if (!fromInput.contains(e.target) && !fromSuggestions.contains(e.target)) {
        fromSuggestions.hidden = true;
      }
      if (!toInput.contains(e.target) && !toSuggestions.contains(e.target)) {
        toSuggestions.hidden = true;
      }
      if (tripStopInput && tripStopSuggestions && !tripStopInput.contains(e.target) && !tripStopSuggestions.contains(e.target)) {
        tripStopSuggestions.hidden = true;
      }
    });

    // Map click buttons
    setFromMapBtn.addEventListener('click', () => enterMapClickMode('from'));
    setToMapBtn.addEventListener('click', () => enterMapClickMode('to'));
    if (addTripMapBtn) addTripMapBtn.addEventListener('click', () => enterMapClickMode('trip'));
    cancelMapClickBtn.addEventListener('click', exitMapClickMode);

    // Actions
    swapBtn.addEventListener('click', swapWaypoints);
    clearBtn.addEventListener('click', () => clearAll(true));
    routeBtn.addEventListener('click', () => {
      if (plannerMode === 'trip') computeTrip();
      else computeRoute();
    });
  }

  // Boot
  document.addEventListener('DOMContentLoaded', () => {
    initLabelsToggle();
    initMap();
    setupEventListeners();
    loadCities();
  });
})();
