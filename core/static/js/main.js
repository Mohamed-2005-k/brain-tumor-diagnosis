/**
 * Script principal — page d'accueil
 * Gestion upload, affichage métadonnées, lancement analyse AJAX
 */
(function () {
    'use strict';

    const fileInput = document.getElementById('fileInput');
    const selectBtn = document.getElementById('selectBtn');
    const uploadZone = document.getElementById('uploadZone');
    const fileInfo = document.getElementById('fileInfo');
    const startBtn = document.getElementById('startBtn');
    const progressSection = document.getElementById('progressSection');
    const progressBar = document.getElementById('progressBar');
    const progressMessage = document.getElementById('progressMessage');

    let selectedFile = null;

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' o';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' Ko';
        return (bytes / (1024 * 1024)).toFixed(2) + ' Mo';
    }

    function handleFile(file) {
        if (!file) return;

        const allowed = ['image/png', 'image/jpeg', 'image/tiff'];
        const ext = file.name.split('.').pop().toLowerCase();
        const allowedExt = ['png', 'jpg', 'jpeg', 'tif', 'tiff'];

        if (!allowedExt.includes(ext)) {
            alert('Format non supporté. Utilisez PNG, JPG ou TIF.');
            return;
        }

        selectedFile = file;
        document.getElementById('fileName').textContent = file.name;
        document.getElementById('fileSize').textContent = formatFileSize(file.size);
        document.getElementById('fileFormat').textContent = ext.toUpperCase();

        fileInfo.classList.remove('hidden');
        startBtn.disabled = false;
    }

    selectBtn.addEventListener('click', () => fileInput.click());
    uploadZone.addEventListener('click', (e) => {
        if (e.target !== selectBtn && !selectBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        handleFile(e.dataTransfer.files[0]);
    });

    function updateTimeline(step) {
        document.querySelectorAll('.timeline-step').forEach((el) => {
            const s = parseInt(el.dataset.step);
            el.classList.remove('active', 'completed');
            if (s < step) el.classList.add('completed');
            else if (s === step) el.classList.add('active');
        });
    }

    function pollProgress(patientId) {
        const interval = setInterval(async () => {
            try {
                const resp = await fetch(`/api/progress/${patientId}/`);
                const data = await resp.json();

                progressBar.style.width = data.percent + '%';
                progressMessage.textContent = data.message;
                updateTimeline(data.step);

                if (data.error) {
                    clearInterval(interval);
                    progressMessage.textContent = 'Erreur : ' + data.error;
                    startBtn.disabled = false;
                    return;
                }

                if (data.done) {
                    clearInterval(interval);
                    window.location.href = `/result/${patientId}/`;
                }
            } catch (err) {
                clearInterval(interval);
                progressMessage.textContent = 'Erreur de communication avec le serveur.';
                startBtn.disabled = false;
            }
        }, 1200);
    }

    startBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        startBtn.disabled = true;
        progressSection.classList.remove('hidden');

        const formData = new FormData();
        formData.append('mri_image', selectedFile);

        const csrfToken = document.cookie
            .split('; ')
            .find(row => row.startsWith('csrftoken='))
            ?.split('=')[1];

        try {
            const resp = await fetch('/api/analyze/', {
                method: 'POST',
                body: formData,
                headers: csrfToken ? { 'X-CSRFToken': csrfToken } : {},
            });

            const data = await resp.json();

            if (data.error) {
                alert(data.error);
                startBtn.disabled = false;
                return;
            }

            pollProgress(data.patient_id);
        } catch (err) {
            alert('Erreur lors du lancement de l\'analyse.');
            startBtn.disabled = false;
        }
    });
})();
