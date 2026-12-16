# Model Registry

Use this page to search and download trained RouteE Powertrain models.

<!-- Styling for the dynamic portions of the page. -->
<style>
  .dashboard-container {
    max-width: 100%;
    margin: 20px 0;
    color: var(--pst-color-text-base, #333);
  }
  .filters-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
    padding: 16px;
    background: var(--pst-color-surface, #f8f9fa);
    border-radius: 8px;
    border: 1px solid var(--pst-color-border, #ddd);
  }
  .filters-grid input,
  .filters-grid select {
    padding: 8px 12px;
    border: 1px solid var(--pst-color-border, #ccc);
    border-radius: 6px;
    font-size: 0.95rem;
    background-color: var(--pst-color-background, #fff);
    color: var(--pst-color-text-base, #333);
  }
  .filters-grid input:focus,
  .filters-grid select:focus,
  .model-version-select:focus {
    border-color: #ff7f0e;
    outline: none;
    box-shadow: 0 0 0 3px rgba(255, 127, 14, 0.25);
  }
  #model-search-input {
    grid-column: 1 / -1;
  }
  .btn-reset {
    padding: 8px 12px;
    background-color: var(--pst-color-background, #fff);
    color: var(--pst-color-text-muted, #555);
    border: 1px solid var(--pst-color-border, #ccc);
    border-radius: 6px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.2s ease;
    box-sizing: border-box;
  }
  .btn-reset:hover {
    background-color: #e2e6ea;
  }
  .result-card {
    border: 1px solid var(--pst-color-border, #ddd);
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 20px;
    background: var(--pst-color-background, #fff);
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
  }
  .result-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 10px;
  }
  .result-title {
    margin: 0;
    font-size: 1.3rem;
    color: #0f6cbd;
    font-weight: 600;
  }
  .feature-list {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    list-style: none;
    padding: 0;
    margin: 8px 0 16px 0;
  }
  .feature-list li {
    background: rgba(15, 108, 189, 0.1);
    color: #0f6cbd;
    padding: 4px 10px;
    border-radius: 12px;
    font-size: 0.85rem;
    font-weight: 500;
  }
  .snippet-wrapper {
    position: relative;
    margin: 12px 0;
  }
  .snippet-box {
    background: #1e1e1e;
    color: #d4d4d4;
    padding: 12px 40px 12px 12px;
    border-radius: 6px;
    font-family: var(--pst-font-family-monospace, monospace);
    font-size: 0.85rem;
    white-space: pre-wrap;
    overflow-x: auto;
  }
  .copy-btn {
    position: absolute;
    top: 8px;
    right: 8px;
    background: rgba(255, 255, 255, 0.15);
    border: none;
    color: #fff;
    padding: 4px 8px;
    border-radius: 4px;
    cursor: pointer;
    font-size: 0.75rem;
    font-weight: 600;
  }
  .copy-btn:hover {
    background: rgba(255, 255, 255, 0.3);
  }
  .actions-row {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 16px;
  }
  .feature-set-card {
    border: 1px solid var(--pst-color-border, #e5e5e5);
    border-radius: 8px;
    padding: 14px;
    margin-top: 12px;
    background: var(--pst-color-surface, #fafafa);
  }
  .feature-set-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }
  .feature-set-title {
    font-size: 0.95rem;
    font-weight: 700;
    margin: 0;
    color: var(--pst-color-text-base, #333);
  }
  .version-label {
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--pst-color-text-muted, #777);
  }
  .btn-download {
    display: inline-flex;
    align-items: center;
    padding: 8px 16px;
    background: #0f6cbd;
    color: white !important;
    text-decoration: none !important;
    border-radius: 6px;
    font-size: 0.9rem;
    font-weight: 600;
    border: none;
    cursor: pointer;
  }
  .btn-download:hover {
    background: #0a4b85;
  }
  .model-version-select {
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid var(--pst-color-border, #ccc);
    background-color: var(--pst-color-background, #fff);
    color: var(--pst-color-text-base, #333);
    font-size: 0.85rem;
  }
  #status-message {
    font-size: 1.1rem;
    text-align: center;
    padding: 40px 20px;
    color: var(--pst-color-text-muted, #666);
  }
  .snippet-box .token-keyword { color: #c586c0; }
  .snippet-box .token-variable { color: #9cdcfe; }
  .snippet-box .token-function { color: #dcdcaa; }
  .snippet-box .token-string { color: #ce9178; }
  .snippet-box .token-punctuation { color: #d4d4d4; }
</style>

<!-- Base div that everything gets dynamically added into -->
<div class="dashboard-container">
  <div class="filters-grid">
    <input type="text" id="model-search-input" placeholder="Search models, powertrain, features...">
    <select id="make-filter"><option value="">All Makes</option></select>
    <select id="model-filter"><option value="">All Models</option></select>
    <select id="powertrain-filter"><option value="">All Powertrains</option></select>
    <select id="architecture-filter"><option value="">All Architectures</option></select>
    <input type="number" id="year-min" placeholder="Year Min">
    <input type="number" id="year-max" placeholder="Year Max">
    <button id="reset-filters" class="btn-reset">Reset</button>
  </div>
  <div id="results-container">
    <div id="status-message">Loading model registry...</div>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/jszip/3.10.1/jszip.min.js"></script>

<!-- The script controlling the dynamic portions of the page. -->
<script>
document.addEventListener('DOMContentLoaded', () => {

  // URLs used to fetch content from Hugging Face. If repo moved, only BASE_URL needs updated.
  const BASE_URL = `https://huggingface.co/NatLabRockies/routee-powertrain-model-library/raw/main/`;
  const INDEX_URL = BASE_URL + `v2/index.json`;
  const HF_RESOLVE = BASE_URL.replace('/raw/main/', '/resolve/main/');
  const HF_API_BASE = BASE_URL.replace('https://huggingface.co/', 'https://huggingface.co/api/models/').replace('/raw/main/', '/tree/main/');

  let allModels = [];
  let vehicleGroups = [];
  let currentRenderedGroups = [];

  // --- DOM Elements ---
  const searchInput = document.getElementById('model-search-input');
  const makeFilter = document.getElementById('make-filter');
  const modelFilter = document.getElementById('model-filter');
  const powertrainFilter = document.getElementById('powertrain-filter');
  const yearMinInput = document.getElementById('year-min');
  const yearMaxInput = document.getElementById('year-max');
  const resultsContainer = document.getElementById('results-container');
  const architectureFilter = document.getElementById('architecture-filter');
  const resetBtn = document.getElementById('reset-filters');

  // --- Utility Functions ---

  /** Capitalizes words in a string. Words 3 letters or less all letters are capitalized. */
  const formatTitle = (value) => {
    if (!value) return 'Unknown';
    return String(value)
      .replace(/_/g, ' ')
      .split(' ')
      .map(word => word.length <= 3 ? word.toUpperCase() : word.charAt(0).toUpperCase() + word.slice(1))
      .join(' ');
  };

  /** Applies syntax highlighting to a Python snippet. */
  /** This one could be removed but it was bugging me to have code without syntax highlighting */
  const highlightPySnippet = (code) => {
    if (!code) return '';

    // Regex patterns for Python tokens
    const tokenRegex = /(".*?")|\b(import|as)\b|\b(load_model)\b|\b(pt|model)\b|([=().,])/g;

    // Wrap tokens in styling
    return code.replace(tokenRegex, (match, string, keyword, fn, variable, punctuation) => {
      if (string) return `<span class="token-string">${string}</span>`;
      else if (keyword) return `<span class="token-keyword">${keyword}</span>`;
      else if (fn) return `<span class="token-function">${fn}</span>`;
      else if (variable) return `<span class="token-variable">${variable}</span>`;
      else if (punctuation) return `<span class="token-punctuation">${punctuation}</span>`;
      return match;
    });
  };

  /** Formatting for architecture keys. */
  const formatArchitectureTag = (value) => {
    const labels = { random_forest: 'Random Forest', ngboost: 'NGBoost', cnn: 'CNN' };
    return labels[String(value || '').toLowerCase()] || formatTitle(value);
  };

  /** Parses various year formats (number, array) into a range (used for searching) and display format (used in the vehicle card titles). */
  const parseYears = (yearData) => {
    if (!yearData) return { min: null, max: null, display: 'N/A' };

    if (Array.isArray(yearData)) {
      const years = yearData.map(Number).filter(n => !isNaN(n));
      if (years.length > 0) {
        const min = Math.min(...years);
        const max = Math.max(...years);
        const display = min === max ? String(min) : `${min}-${max}`;
        return { min, max, display };
      }
    }

    if (typeof yearData === 'number') {
      return { min: yearData, max: yearData, display: String(yearData) };
    }

    return { min: null, max: null, display: 'N/A' };
  };


  // --- Data Processing ---

  /** Takes a raw model object and pulls out the needed properties. */
  const processModelData = (model) => {
    const id = model.model_id || {};
    const modelIdString = String(model.path).replace('v2/', '');

    return {
      ...model,
      make: id.make || 'Unknown',
      vehicleModel: model.vehicle_model || 'Unknown',
      powertrain: model.powertrain_type || 'Unknown',
      version: parseInt(id.version, 10) || 0,
      architectureTag: model.architecture_tag || 'unknown',
      variantName: formatTitle(id.config_slug || '').replace("RF ", "Random Forest ").replace("NGB ", "NGBoost "),
      modelPath: model.path || '',
      yearRange: parseYears(id.year),
      // NGBoost binaries are pickles, which load only with an explicit opt-in.
      pySnippet: model.architecture_tag === 'ngboost'
        ? `import routee.powertrain as pt\n\nmodel = pt.load_model("${modelIdString}", allow_pickle=True)`
        : `import routee.powertrain as pt\n\nmodel = pt.load_model("${modelIdString}")`
    };
  };

  /** Groups the flat list of models. */
  /** Groups first by make, model, powertrain, and year. */
  /** Then groups by estimator type and feature set. */
  const groupModelsByVehicle = (models) => {
    // Create groups
    const groups = models.reduce((acc, model) => {
      const yearKey = model.yearRange ? model.yearRange.display : 'unknown';
      const key = `${model.make}|${model.vehicleModel}|${model.powertrain}|${yearKey}`.toLowerCase();

      if (!acc[key]) {
        acc[key] = { key, make: model.make, vehicle: model.vehicleModel, powertrain: model.powertrain, yearRange: model.yearRange, featureSets: {} };
      }

      const featureKey = `${model.architectureTag}|${model.variantName}`;
      if (!acc[key].featureSets[featureKey]) {
        acc[key].featureSets[featureKey] = [];
      }

      acc[key].featureSets[featureKey].push(model);
      return acc;
    }, {});

    // Organize the groups by version number (most recent (highest) first)
    return Object.values(groups).map((group, groupIndex) => {
      group.featureSetsList = Object.values(group.featureSets).map((versions, fsIndex) => {
        versions.sort((a, b) => b.version - a.version);
        return { fsIndex, versions, selectedVersionIndex: 0 };
      });
      return group;
    });
  };

  /** Re-populates the model dropdown based on the currently selected make */
  const updateModelOptions = (models = allModels) => {
    const sourceModels = Array.isArray(models) ? models : [];
    const selectedMake = makeFilter.value;
    const currentSelectedModel = modelFilter.value;

    modelFilter.innerHTML = '<option value="">All Models</option>';
    const filteredModels = selectedMake ? sourceModels.filter(m => m.make === selectedMake) : sourceModels;
    const uniqueModels = [...new Set(filteredModels.map(m => m.vehicleModel).filter(Boolean))].sort();

    uniqueModels.forEach(m => {
      modelFilter.add(new Option(formatTitle(m), m));
    });

    if (uniqueModels.includes(currentSelectedModel)) {
      modelFilter.value = currentSelectedModel;
    } else {
      modelFilter.value = "";
    }
  };

  /** Populates the filters - Make, Powertrain, and Architecture are static, Model populates dynamically based on the value of the makeFilter. */
  /** It'd be easier if they were all static but it bugged me. */
  const populateFilters = (models) => {
    const getOptions = (key) => [...new Set(models.map(m => m[key]).filter(Boolean))].sort();

    getOptions('make').forEach(v => makeFilter.add(new Option(formatTitle(v), v)));
    getOptions('powertrain').forEach(v => powertrainFilter.add(new Option(String(v).replace(/_/g, ' '), v)));
    getOptions('architectureTag').forEach(arch => architectureFilter.add(new Option(formatArchitectureTag(arch), arch)));

    updateModelOptions(models);
  };


  // --- Rendering Functions ---
  const renderFeatureSetCard = (fsData, groupIndex, selectedVersionIndex = 0) => {
    const model = fsData.versions[selectedVersionIndex];
    const hasMultipleVersions = fsData.versions.length > 1;

    // Add dropdown for previous version only if there are multiple model versions
    let versionSelector = '';
    if (hasMultipleVersions) {
      const options = fsData.versions.map((v, i) =>
        `<option value="${i}" ${i === selectedVersionIndex ? 'selected' : ''}>Version ${v.version}${i === 0 ? ' (Latest)' : ''}</option>`
      ).join('');

      versionSelector = `
        <select class="model-version-select" data-group-index="${groupIndex}" data-fs-index="${fsData.fsIndex}">
          ${options}
        </select>
      `;
    } else {
      versionSelector = `<span class="version-label">v${model.version}</span>`;
    }

    // Model + feature set card
    return `
      <div class="feature-set-card">
        <div class="feature-set-header">
          <h3 class="feature-set-title">${model.variantName}</h3>
          ${versionSelector}
        </div>
        <div style="font-size: 0.85rem; font-weight: bold;">Expected Features:</div>
        <ul class="feature-list">
          ${(model.feature_names || []).map(f => `<li>${f}</li>`).join('') || '<li>No features listed</li>'}
        </ul>
        ${model.composite_key ? `<div style="font-size: 0.85rem;"><strong>Whole vehicle, for routee-compass:</strong> <code>${model.composite_key}</code></div>` : ''}
        <div class="snippet-wrapper">
          <button class="copy-btn">Copy</button>
          <div class="snippet-box">${highlightPySnippet(model.pySnippet)}</div>
        </div>
        <div class="actions-row" style="margin-top: 10px; justify-content: flex-start;">
          <button class="btn-download" data-model-path="${model.modelPath}">Download Model</button>
        </div>
      </div>`;
  };

  // Delineate Random Forest / NGBoost / CNN within a vehicle
  const renderArchitectureGroup = (arch, featureSets, groupIndex) => `
    <div style="margin-top: 24px;">
      <h2 style="margin: 0 0 8px 0; font-size: 1.4rem; color: var(--pst-color-text-base, #333); font-weight: 600;">
        ${formatArchitectureTag(arch)}
      </h2>
      <hr style="border: 0; border-top: 2px solid var(--pst-color-border, #eee); margin-bottom: 16px;">
      <div style="display: grid; gap: 12px;">
        ${featureSets.map(fs => renderFeatureSetCard(fs, groupIndex, fs.selectedVersionIndex)).join('')}
      </div>
    </div>`;

  const getVersionYearDisplay = (range) => {
    if (!range || !range.display) return 'N/A';
    return range.display;
  };

  // Limit vehicle card contents by current filters + search
  const renderVehicleContent = (group, filterArch, groupIndex) => {
    const query = searchInput.value.toLowerCase().trim();
    const searchTerms = query.split(/\s+/).filter(Boolean);

    const byArch = group.featureSetsList.reduce((acc, fsData) => {
      const latestModel = fsData.versions[0];
      if (filterArch && latestModel.architectureTag != filterArch) return acc;

      if (searchTerms.length > 0) {
        const allYears = [];
        if (group.yearRange) {
          for (let y = group.yearRange.min; y <= group.yearRange.max; y++) allYears.push(String(y));
        }
        const searchableMetadata = [
          group.make, group.vehicle, group.powertrain,
          latestModel.architectureTag, latestModel.variantName,
          ...(latestModel.feature_names || []),
          ...allYears
        ].map(str => String(str || '').toLowerCase());

        const matchesAllTerms = searchTerms.every(term =>
          searchableMetadata.some(meta => meta.includes(term))
        );
        if (!matchesAllTerms) return acc;
      }

      (acc[latestModel.architectureTag] = acc[latestModel.architectureTag] || []).push(fsData);
      return acc;
    }, {});

    const content = Object.entries(byArch).map(([arch, featureSets]) => renderArchitectureGroup(arch, featureSets, groupIndex)).join('');
    return content || '<div style="padding: 20px; text-align: center; color: #777;">No models match the search terms.</div>';
  };

  // Vehicle card
  const renderVehicleCard = (group, groupIndex) => {
    const card = document.createElement('div');
    card.className = 'result-card';
    card.dataset.groupIndex = groupIndex;

    const activeArch = architectureFilter.value;
    card.innerHTML = `
      <div class="result-header">
        <div>
          <h2 class="result-title"><span class="year-display">${getVersionYearDisplay(group.yearRange)}</span> ${formatTitle(group.make)} ${formatTitle(group.vehicle)}</h2>
          <div style="font-weight: bold; text-transform: uppercase;">${String(group.powertrain).replace(/_/g, ' ')}</div>
        </div>
      </div>
      <div class="feature-sets-container">${renderVehicleContent(group, activeArch, groupIndex)}</div>
    `;
    resultsContainer.appendChild(card);
  };

  // Page render
  const renderResults = (filteredGroups) => {
    resultsContainer.innerHTML = '';
    currentRenderedGroups = filteredGroups;
    if (filteredGroups.length === 0) {
      resultsContainer.innerHTML = '<div id="status-message">No models match your search criteria.</div>';
      return;
    }
    filteredGroups.forEach((group, index) => renderVehicleCard(group, index));
  };


  // --- Event Handlers ---

  const handleSearch = () => {
    // Dropdown and Year Range Filters
    const query = searchInput.value.toLowerCase().trim();
    const make = makeFilter.value;
    const model = modelFilter.value;
    const pt = powertrainFilter.value;
    const arch = architectureFilter.value;
    const yearMin = parseInt(yearMinInput.value, 10) || null;
    const yearMax = parseInt(yearMaxInput.value, 10) || null;

    const filtered = vehicleGroups.filter(group => {
      if (make && group.make !== make) return false;
      if (model && group.vehicle !== model) return false;
      if (pt && group.powertrain !== pt) return false;

      if (yearMin && group.yearRange && group.yearRange.max < yearMin) return false;
      if (yearMax && group.yearRange && group.yearRange.min > yearMax) return false;

      if (arch) {
        const hasMatchingArch = group.featureSetsList.some(fs => fs.versions.some(m => m.architectureTag === arch));
        if (!hasMatchingArch) return false;
      }

      // Text Search
      if (query) {
        const searchTerms = query.split(/\s+/).filter(Boolean);
        const allYears = group.yearRange ?
          Array.from({length: group.yearRange.max - group.yearRange.min + 1}, (_, i) => String(group.yearRange.min + i)) : [];

        const groupArchs = group.featureSetsList.map(fs => fs.versions[0].architectureTag || '');
        const groupFeatures = group.featureSetsList.flatMap(fs => fs.versions[0].feature_names || []);
        const groupVariants = group.featureSetsList.map(fs => fs.versions[0].variantName || '');

        const searchableMetadata = [
          group.make,
          group.vehicle,
          group.powertrain,
          ...allYears,
          ...groupArchs,
          ...groupFeatures,
          ...groupVariants
        ].map(str => String(str).toLowerCase());

        const matchesAllTerms = searchTerms.every(term =>
          searchableMetadata.some(meta => meta.includes(term))
        );

        if (!matchesAllTerms) return false;
      }

      return true;
    });

    renderResults(filtered);
  };

  const handleReset = () => {
    searchInput.value = '';
    makeFilter.value = '';
    modelFilter.value = '';
    powertrainFilter.value = '';
    architectureFilter.value = '';
    yearMinInput.value = '';
    yearMaxInput.value = '';

    updateModelOptions(allModels);
    handleSearch();
  };

  resetBtn.addEventListener('click', handleReset);

  const handleEventDelegation = (e) => {
    if (e.target.matches('.model-version-select')) {
      if (e.type !== 'change') return;
      const groupIndex = e.target.dataset.groupIndex;
      const fsIndex = parseInt(e.target.dataset.fsIndex, 10);
      const versionIndex = parseInt(e.target.value, 10);

      const group = currentRenderedGroups[groupIndex];
      if (group) {
        const fsData = group.featureSetsList.find(fs => fs.fsIndex === fsIndex);
        if (fsData) {
          fsData.selectedVersionIndex = versionIndex;
          const card = e.target.closest('.feature-set-card');
          card.outerHTML = renderFeatureSetCard(fsData, groupIndex, versionIndex);
        }
      }
    }

    if (e.target.matches('.copy-btn')) {
      const snippet = e.target.nextElementSibling.innerText;
      navigator.clipboard.writeText(snippet).then(() => {
        e.target.textContent = 'Copied!';
        setTimeout(() => { e.target.textContent = 'Copy'; }, 2000);
      });
    }

    if (e.target.matches('.btn-download')) {
      const btn = e.target;
      const modelPath = btn.dataset.modelPath;
      if (modelPath) downloadModelZip(btn, modelPath);
    }
  };

  /** Handles downloading the models - fetches all files in the model's folder and packages them into a .zip */
  const downloadModelZip = async (btn, modelPath) => {
    const HF_API = HF_API_BASE + modelPath;

    btn.textContent = 'Fetching...';
    btn.disabled = true;

    try {
      const fileList = await fetch(HF_API).then(r => {
        if (!r.ok) throw new Error(`API ${r.status}`);
        return r.json();
      });

      const files = fileList.filter(f => f.type === 'file');
      if (files.length === 0) throw new Error('No files found at path.');

      const zip = new JSZip();
      let completed = 0;

      await Promise.all(files.map(async (f) => {
        const response = await fetch(HF_RESOLVE + f.path);
        if (!response.ok) throw new Error(`Failed to fetch ${f.path}`);
        const blob = await response.blob();
        zip.file(f.path.split('/').pop(), blob);
        completed++;
        btn.textContent = `Downloading ${completed}/${files.length}...`;
      }));

      const zipBlob = await zip.generateAsync({ type: 'blob' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(zipBlob);
      a.download = `${modelPath.replace(/\//g, '_').replace('v2_', '')}.zip`;
      a.click();
      URL.revokeObjectURL(a.href);

    } catch (err) {
      console.error('Download failed:', err);
      btn.textContent = 'Error — Retry';
      btn.disabled = false;
      return;
    }

    btn.textContent = 'Download Model';
    btn.disabled = false;
  };

  const init = async () => {
    document.querySelectorAll('.filters-grid input, .filters-grid select').forEach(el => el.value = '');

    try {
      const response = await fetch(INDEX_URL);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const rawData = await response.json();

      allModels = (rawData.models || []).map(processModelData);
      vehicleGroups = groupModelsByVehicle(allModels);

      populateFilters(allModels);
      renderResults(vehicleGroups);

    } catch (error) {
      resultsContainer.innerHTML = `<div id="status-message" style="color: #d9534f;"><strong>Error: Failed to load model catalog.</strong><br><span>Could not fetch data from ${INDEX_URL}.</span></div>`;
      console.error('Failed to load index.json:', error);
    }
  };

  [searchInput, makeFilter, modelFilter, powertrainFilter, architectureFilter, yearMinInput, yearMaxInput].forEach(el =>
    el.addEventListener('input', handleSearch)
  );

  makeFilter.addEventListener('change', () => {
    updateModelOptions(allModels);
    handleSearch();
  });

  resultsContainer.addEventListener('change', handleEventDelegation);
  resultsContainer.addEventListener('click', handleEventDelegation);

  init();
});
</script>
