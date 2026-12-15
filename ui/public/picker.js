// Preserve the real form field, native validation and React's change event.
(() => {
  let current = null;
  const field = (node) =>
    node instanceof HTMLSelectElement &&
    !node.multiple &&
    node.size < 2 &&
    !node.matches(":disabled");
  function open(select) {
    if (!field(select) || !select.options.length) return;
    const same = current?.select === select;
    current?.finish();
    if (same) return;
    const controller = new AbortController(),
      signal = controller.signal;
    const options = Array.from(select.options);
    const menu = document.createElement("div");
    const label =
      select.getAttribute("aria-label") ||
      select.labels?.[0]?.firstChild?.textContent?.trim() ||
      "Choose an option";
    menu.setAttribute("role", "listbox");
    menu.setAttribute("aria-label", label);
    menu.tabIndex = -1;
    menu.className = "inkOptions";
    menu.id = "cadence-options";
    if (menu.showPopover) menu.setAttribute("popover", "manual");
    const items = options.map((option, i) => {
      const item = document.createElement("div");
      item.id = "ink-item-" + i;
      item.setAttribute("role", "option");
      item.setAttribute("aria-selected", String(option.selected));
      item.setAttribute("aria-disabled", String(option.disabled));
      item.textContent = option.text;
      item.addEventListener("pointermove", () => {
        if (!option.disabled) highlight(i, false);
      });
      item.addEventListener("click", () => commit(i));
      menu.append(item);
      return item;
    });
    let active = Math.max(0, select.selectedIndex),
      find = "",
      last = 0;
    function highlight(i, scroll = true) {
      if (i < 0 || i >= items.length) return;
      items[active]?.classList.remove("highlight");
      active = i;
      const row = items[active];
      row.classList.add("highlight");
      menu.setAttribute("aria-activedescendant", row.id);
      if (scroll) {
        if (row.offsetTop < menu.scrollTop) menu.scrollTop = row.offsetTop - 5;
        if (
          row.offsetTop + row.offsetHeight >
          menu.scrollTop + menu.clientHeight
        )
          menu.scrollTop =
            row.offsetTop + row.offsetHeight - menu.clientHeight + 5;
      }
    }
    function finish(restore = true) {
      if (signal.aborted) return;
      controller.abort();
      current = null;
      observer.disconnect();
      menu.remove();
      select.removeAttribute("aria-controls");
      select.removeAttribute("aria-expanded");
      select.removeAttribute("data-picked");
      if (restore && select.isConnected) select.focus({ preventScroll: true });
    }
    function commit(i) {
      if (!options[i] || options[i].disabled) return;
      const changed = i !== select.selectedIndex;
      select.selectedIndex = i;
      finish();
      if (changed)
        for (const type of ["input", "change"])
          select.dispatchEvent(new Event(type, { bubbles: true }));
    }
    function place() {
      const r = select.getBoundingClientRect(),
        gap = 7,
        margin = 12,
        below = innerHeight - r.bottom - margin - gap,
        above = r.top - margin - gap;
      const up =
        below < Math.min(280, options.length * 45 + 14) && above > below;
      const width = Math.min(Math.max(r.width, 212), innerWidth - 2 * margin);
      Object.assign(menu.style, {
        width: width + "px",
        maxHeight: Math.max(65, Math.min(310, up ? above : below)) + "px",
        left:
          Math.max(margin, Math.min(r.left, innerWidth - margin - width)) +
          "px",
        top: up ? "auto" : r.bottom + gap + "px",
        bottom: up ? innerHeight - r.top + gap + "px" : "auto",
        transformOrigin: up ? "bottom" : "top",
      });
    }
    const observer = new MutationObserver(() => {
      if (
        !select.isConnected ||
        select.matches(":disabled") ||
        !select.getClientRects().length
      )
        finish(false);
    });
    current = { select, finish };
    (select.closest("dialog") || document.body).append(menu);
    if (menu.showPopover) menu.showPopover();
    select.setAttribute("aria-expanded", "true");
    select.setAttribute("aria-controls", menu.id);
    select.dataset.picked = "yes";
    place();
    menu.focus({ preventScroll: true });
    highlight(active);
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributeFilter: ["disabled", "open"],
    });
    window.addEventListener("resize", place, { signal });
    document.addEventListener(
      "scroll",
      (e) => {
        if (!menu.contains(e.target)) place();
      },
      { capture: true, signal },
    );
    document.addEventListener(
      "focusin",
      (e) => {
        if (!menu.contains(e.target) && e.target !== select) finish(false);
      },
      { capture: true, signal },
    );
    document.addEventListener(
      "pointerdown",
      (e) => {
        if (!menu.contains(e.target) && e.target !== select) finish(false);
      },
      { capture: true, signal },
    );
    menu.addEventListener("keydown", (e) => {
      const k = e.key;
      if (k === "Tab") {
        finish();
        return;
      }
      if (e.metaKey || e.ctrlKey) return;
      e.stopPropagation();
      e.preventDefault();
      if (k === "Escape") return finish();
      const typing = find && performance.now() - last <= 700;
      if (k === "Enter" || (k === " " && !typing)) return commit(active);
      let direction = k === "ArrowUp" || k === "End" ? -1 : 1;
      if (["ArrowUp", "ArrowDown", "Home", "End"].includes(k)) {
        const start = k === "Home" ? -1 : k === "End" ? options.length : active;
        for (let j = 1; j <= options.length; j++) {
          let i = (start + j * direction + options.length) % options.length;
          if (!options[i].disabled) return highlight(i);
        }
      } else if (k.length === 1) {
        const t = performance.now();
        find = (t - last > 700 ? "" : find) + k.toLowerCase();
        last = t;
        highlight(
          options.findIndex(
            (o) => !o.disabled && o.text.toLowerCase().startsWith(find),
          ),
        );
      }
    });
  }
  document.addEventListener(
    "mousedown",
    (e) => {
      if (field(e.target) && e.button === 0) e.preventDefault();
    },
    true,
  );
  document.addEventListener(
    "click",
    (e) => {
      if (field(e.target)) {
        e.preventDefault();
        open(e.target);
      }
    },
    true,
  );
  document.addEventListener(
    "keydown",
    (e) => {
      if (
        field(e.target) &&
        ["ArrowDown", "ArrowUp", " ", "Enter", "F4"].includes(e.key)
      ) {
        e.preventDefault();
        open(e.target);
      }
    },
    true,
  );
})();
