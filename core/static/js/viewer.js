/**
 * Visualiseur d'images interactif — zoom, pan, opacité masque
 */
(function () {
    'use strict';

    if (!window.resultImages) return;

    const images = window.resultImages;
    const viewerContainer = document.getElementById('viewerContainer');
    const viewerInner = document.getElementById('viewerInner');
    const viewerImage = document.getElementById('viewerImage');
    const overlayMask = document.getElementById('overlayMask');
    const opacityControl = document.getElementById('opacityControl');
    const opacitySlider = document.getElementById('opacitySlider');
    const opacityValue = document.getElementById('opacityValue');

    let scale = 1;
    let panX = 0;
    let panY = 0;
    let isPanning = false;
    let startX = 0;
    let startY = 0;
    let currentTab = 'original';

    function applyTransform() {
        viewerInner.style.transform =
            `translate(calc(-50% + ${panX}px), calc(-50% + ${panY}px)) scale(${scale})`;
    }

    function resetView() {
        scale = 1;
        panX = 0;
        panY = 0;
        applyTransform();
    }

    function switchTab(tab) {
        currentTab = tab;
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.tab === tab);
        });

        overlayMask.classList.add('hidden');
        opacityControl.style.display = 'none';

        const src = images[tab] || images.original;
        viewerImage.src = src;

        if (tab === 'overlay') {
            opacityControl.style.display = 'flex';
            overlayMask.src = images.mask || '';
            overlayMask.classList.remove('hidden');
            overlayMask.style.opacity = opacitySlider.value / 100;
        }
    }

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    document.getElementById('zoomIn').addEventListener('click', () => {
        scale = Math.min(scale * 1.25, 5);
        applyTransform();
    });

    document.getElementById('zoomOut').addEventListener('click', () => {
        scale = Math.max(scale / 1.25, 0.25);
        applyTransform();
    });

    document.getElementById('resetView').addEventListener('click', resetView);

    opacitySlider.addEventListener('input', () => {
        const val = opacitySlider.value;
        opacityValue.textContent = val + '%';
        overlayMask.style.opacity = val / 100;
    });

    viewerContainer.addEventListener('mousedown', (e) => {
        isPanning = true;
        startX = e.clientX - panX;
        startY = e.clientY - panY;
    });

    window.addEventListener('mousemove', (e) => {
        if (!isPanning) return;
        panX = e.clientX - startX;
        panY = e.clientY - startY;
        applyTransform();
    });

    window.addEventListener('mouseup', () => { isPanning = false; });

    viewerContainer.addEventListener('wheel', (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 0.9 : 1.1;
        scale = Math.max(0.25, Math.min(5, scale * delta));
        applyTransform();
    });

    resetView();
})();
