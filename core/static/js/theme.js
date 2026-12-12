/**
 * Mode sombre — persistance via localStorage
 */
(function () {
    'use strict';

    const STORAGE_KEY = 'darkMode';

    function isDarkModeEnabled() {
        return localStorage.getItem(STORAGE_KEY) === 'true';
    }

    function applyTheme(dark) {
        document.body.classList.toggle('dark-mode', dark);
    }

    function setTheme(dark) {
        localStorage.setItem(STORAGE_KEY, dark ? 'true' : 'false');
        applyTheme(dark);
    }

    window.initDarkModeToggle = function () {
        const toggle = document.getElementById('darkModeToggle');
        if (!toggle) return;

        toggle.checked = isDarkModeEnabled();
        toggle.addEventListener('change', function () {
            setTheme(toggle.checked);
        });
    };

    applyTheme(isDarkModeEnabled());

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', window.initDarkModeToggle);
    } else {
        window.initDarkModeToggle();
    }
})();
