(() => {
  const toggle = document.querySelector('.nav-toggle');
  const links = document.querySelector('.nav-links');
  if (toggle && links) {
    toggle.addEventListener('click', () => {
      const open = links.classList.toggle('is-open');
      toggle.setAttribute('aria-expanded', String(open));
    });
    links.querySelectorAll('a').forEach((link) => link.addEventListener('click', () => {
      links.classList.remove('is-open');
      toggle.setAttribute('aria-expanded', 'false');
    }));
  }

  const navItems = [...document.querySelectorAll('.nav-links a[href^="#"]')];
  const sections = navItems
    .map((item) => document.querySelector(item.getAttribute('href')))
    .filter(Boolean);
  let activeFrame = 0;

  const updateActiveSection = () => {
    activeFrame = 0;
    if (!sections.length) return;

    const marker = window.scrollY + 112;
    let current = sections[0].id;
    sections.forEach((section) => {
      const top = section.getBoundingClientRect().top + window.scrollY;
      if (top <= marker) current = section.id;
    });

    navItems.forEach((item) => {
      const active = item.getAttribute('href') === `#${current}`;
      item.classList.toggle('is-active', active);
      if (active) item.setAttribute('aria-current', 'page');
      else item.removeAttribute('aria-current');
    });
  };

  const scheduleActiveSectionUpdate = () => {
    if (!activeFrame) activeFrame = window.requestAnimationFrame(updateActiveSection);
  };

  window.addEventListener('scroll', scheduleActiveSectionUpdate, { passive: true });
  window.addEventListener('resize', scheduleActiveSectionUpdate);
  updateActiveSection();

  document.querySelectorAll('[data-hero-stream]').forEach((marquee) => {
    const track = marquee.querySelector('.hero-marquee-track');
    if (!track || track.dataset.looped === 'true') return;

    // Static cards remain in the HTML; cloning that group keeps the horizontal stream seamless.
    const cards = track.innerHTML;
    track.innerHTML = cards + cards;
    track.dataset.looped = 'true';
  });

  const resultTabs = [...document.querySelectorAll('[data-result-tab]')];
  const resultPanels = [...document.querySelectorAll('[data-result-panel]')];
  const activateResultTab = (name) => {
    resultTabs.forEach((tab) => {
      const active = tab.dataset.resultTab === name;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    resultPanels.forEach((panel) => {
      const active = panel.dataset.resultPanel === name;
      panel.hidden = !active;
      panel.classList.toggle('is-active', active);
    });
  };
  resultTabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activateResultTab(tab.dataset.resultTab));
    tab.addEventListener('keydown', (event) => {
      if (!['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp'].includes(event.key)) return;
      event.preventDefault();
      const direction = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : -1;
      resultTabs[(index + direction + resultTabs.length) % resultTabs.length].focus();
    });
  });

  document.querySelectorAll('.copy-button').forEach((button) => {
    button.addEventListener('click', async () => {
      const target = document.getElementById(button.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText);
        const original = button.textContent;
        button.textContent = 'Copied';
        window.setTimeout(() => { button.textContent = original; }, 1400);
      } catch (error) {
        button.textContent = 'Select manually';
        window.setTimeout(() => { button.textContent = 'Copy'; }, 1400);
      }
    });
  });
})();
