const DEFAULT_LOCALE = "ko";
const LOCALE_STORAGE_KEY = "piufeets_lang";
const LOCALE_RE = /^[a-z]{2}(?:-[A-Z]{2})?$/;

let activeLocale = DEFAULT_LOCALE;
let activeDict = null;
const loadPromises = new Map();

function sanitizeLocale(value) {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return LOCALE_RE.test(trimmed) ? trimmed : null;
}

function resolveLocale(explicitLocale) {
  const explicit = sanitizeLocale(explicitLocale);
  if (explicit) return explicit;
  if (typeof window !== "undefined" && window.location) {
    try {
      const fromQuery = sanitizeLocale(new URLSearchParams(window.location.search).get("lang"));
      if (fromQuery) return fromQuery;
    } catch {
      // ignore invalid query
    }
  }
  if (typeof localStorage !== "undefined") {
    try {
      const fromStorage = sanitizeLocale(localStorage.getItem(LOCALE_STORAGE_KEY));
      if (fromStorage) return fromStorage;
    } catch {
      // ignore storage restrictions
    }
  }
  return DEFAULT_LOCALE;
}

function lookupPath(dict, key) {
  if (!dict || typeof key !== "string" || !key) return undefined;
  const parts = key.split(".");
  let cur = dict;
  for (const part of parts) {
    if (cur == null || typeof cur !== "object" || !(part in cur)) return undefined;
    cur = cur[part];
  }
  return typeof cur === "string" ? cur : undefined;
}

function formatTemplate(template, vars) {
  if (!vars || typeof vars !== "object") return template;
  return template.replace(/\{([A-Za-z0-9_]+)\}/g, (match, name) =>
    Object.prototype.hasOwnProperty.call(vars, name) && vars[name] !== undefined && vars[name] !== null
      ? String(vars[name])
      : match
  );
}

async function fetchLocaleDict(locale) {
  const url = new URL(`../i18n/${locale}.json`, import.meta.url);
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export function setI18nDict(dict, locale = DEFAULT_LOCALE) {
  activeDict = dict && typeof dict === "object" ? dict : null;
  activeLocale = sanitizeLocale(locale) || DEFAULT_LOCALE;
}

export function getLocale() {
  return activeLocale;
}

export function hasKey(key) {
  return lookupPath(activeDict, key) !== undefined;
}

export async function initI18n(explicitLocale = null) {
  const target = resolveLocale(explicitLocale);
  if (loadPromises.has(target)) {
    const dict = await loadPromises.get(target);
    if (dict) {
      activeDict = dict;
      activeLocale = target;
      if (typeof document !== "undefined" && document.documentElement) {
        document.documentElement.lang = target;
      }
    }
    return dict;
  }

  const p = (async () => {
    try {
      const dict = await fetchLocaleDict(target);
      return { locale: target, dict };
    } catch (err) {
      if (target !== DEFAULT_LOCALE) {
        try {
          const fallbackDict = await fetchLocaleDict(DEFAULT_LOCALE);
          return { locale: DEFAULT_LOCALE, dict: fallbackDict };
        } catch (fallbackErr) {
          console.warn("i18n load failed:", fallbackErr);
          return null;
        }
      }
      console.warn("i18n load failed:", err);
      return null;
    }
  })();

  const dictPromise = p.then((res) => (res ? res.dict : null));
  loadPromises.set(target, dictPromise);
  const res = await p;
  if (res) {
    activeDict = res.dict;
    activeLocale = res.locale;
    if (typeof document !== "undefined" && document.documentElement) {
      document.documentElement.lang = res.locale;
    }
    return res.dict;
  }
  return activeDict;
}

export function t(key, vars = null, fallback = null) {
  const found = lookupPath(activeDict, key);
  const template = found !== undefined ? found : fallback !== null ? fallback : key;
  return formatTemplate(template, vars);
}

export function applyI18n(root = typeof document !== "undefined" ? document : null) {
  if (!root || !activeDict) return;

  for (const el of root.querySelectorAll("[data-i18n]")) {
    const key = el.getAttribute("data-i18n");
    if (key && hasKey(key)) el.textContent = t(key);
  }
  for (const el of root.querySelectorAll("[data-i18n-html]")) {
    const key = el.getAttribute("data-i18n-html");
    if (key && hasKey(key)) el.innerHTML = t(key);
  }
  for (const el of root.querySelectorAll("[data-i18n-placeholder]")) {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key && hasKey(key)) el.setAttribute("placeholder", t(key));
  }
  for (const el of root.querySelectorAll("[data-i18n-title]")) {
    const key = el.getAttribute("data-i18n-title");
    if (key && hasKey(key)) el.setAttribute("title", t(key));
  }
  for (const el of root.querySelectorAll("[data-i18n-aria]")) {
    const key = el.getAttribute("data-i18n-aria");
    if (key && hasKey(key)) el.setAttribute("aria-label", t(key));
  }
}
