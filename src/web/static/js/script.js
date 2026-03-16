document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const loader = document.getElementById('loader');
    const resultCard = document.getElementById('result-card');
    const speciesResult = document.getElementById('species-result');
    const confidenceResult = document.getElementById('confidence-result');
    const resetBtn = document.getElementById('reset-btn');
    const errorMessage = document.getElementById('error-message');

    // Drag & Drop Events
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFile(files[0]);
    });

    // Click to Upload
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    });

    // Reset
    resetBtn.addEventListener('click', () => {
        resultCard.style.display = 'none';
        dropZone.style.display = 'block';
        fileInput.value = ''; // clear input
        errorMessage.style.display = 'none';
    });

    function handleFile(file) {
        if (!file.type.includes('audio') && !file.name.endsWith('.wav')) {
            showError('Please upload a valid .wav audio file.');
            return;
        }

        uploadFile(file);
    }

    function uploadFile(file) {
        // UI State: Loading
        dropZone.style.display = 'none';
        loader.style.display = 'block';
        errorMessage.style.display = 'none';

        const formData = new FormData();
        formData.append('file', file);

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            loader.style.display = 'none';
            if (data.error) {
                showError(data.error);
                dropZone.style.display = 'block';
            } else {
                showResult(data);
            }
        })
        .catch(err => {
            loader.style.display = 'none';
            showError('An error occurred during verification.');
            dropZone.style.display = 'block';
            console.error(err);
        });
    }

    function showResult(data) {
        speciesResult.textContent = data.species;
        confidenceResult.textContent = data.confidence;
        resultCard.style.display = 'block';
    }

    function showError(msg) {
        errorMessage.textContent = msg;
        errorMessage.style.display = 'block';
    }
});
