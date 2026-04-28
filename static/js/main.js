let currentResultId = null;

document.addEventListener('DOMContentLoaded', function() {
    const thresholdInput = document.getElementById('threshold');
    const thresholdValue = document.getElementById('thresholdValue');
    const kernelSizeInput = document.getElementById('kernelSize');
    const kernelValue = document.getElementById('kernelValue');
    const applyMorphologyCheckbox = document.getElementById('applyMorphology');
    const kernelSizeDiv = document.getElementById('kernelSizeDiv');
    const uploadForm = document.getElementById('uploadForm');
    const imageTabs = document.getElementById('imageTabs');
    let compareSliderActive = false;

    thresholdInput.addEventListener('input', function() {
        thresholdValue.textContent = this.value;
    });

    kernelSizeInput.addEventListener('input', function() {
        kernelValue.textContent = this.value;
    });

    applyMorphologyCheckbox.addEventListener('change', function() {
        kernelSizeDiv.style.display = this.checked ? 'block' : 'none';
    });

    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const imageInput = document.getElementById('imageInput');
        const file = imageInput.files[0];
        
        if (!file) {
            showError('请选择一个图像文件');
            return;
        }

        showLoading(true);
        hideResults();

        const formData = new FormData();
        formData.append('image', file);
        formData.append('threshold', thresholdInput.value);
        formData.append('apply_morphology', applyMorphologyCheckbox.checked);
        formData.append('kernel_size', kernelSizeInput.value);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok && data.success) {
                currentResultId = data.result_id;
                displayResults(data);
            } else {
                showError(data.error || '预测失败');
            }
        } catch (error) {
            showError('网络错误: ' + error.message);
        } finally {
            showLoading(false);
        }
    });

    imageTabs.addEventListener('click', function(e) {
        if (e.target.tagName === 'BUTTON' && e.target.hasAttribute('data-tab')) {
            const tabName = e.target.getAttribute('data-tab');
            switchTab(tabName);
            
            imageTabs.querySelectorAll('button').forEach(btn => {
                btn.classList.remove('active');
            });
            e.target.classList.add('active');
        }
    });

    function switchTab(tabName) {
        const tabs = ['overlay', 'original', 'mask', 'compare'];
        tabs.forEach(tab => {
            const tabElement = document.getElementById(tab + 'Tab');
            if (tabElement) {
                tabElement.style.display = (tab === tabName) ? 'block' : 'none';
            }
        });

        if (tabName === 'compare' && !compareSliderActive) {
            initCompareSlider();
        }
    }

    function initCompareSlider() {
        const wrapper = document.getElementById('compareWrapper');
        const slider = document.getElementById('compareSlider');
        const overlay = document.querySelector('.compare-overlay');
        
        if (!wrapper || !slider || !overlay) return;

        compareSliderActive = true;
        let isDragging = false;

        function updateSlider(clientX) {
            const rect = wrapper.getBoundingClientRect();
            let percentage = (clientX - rect.left) / rect.width * 100;
            percentage = Math.max(0, Math.min(100, percentage));
            
            overlay.style.width = percentage + '%';
            slider.style.left = percentage + '%';
        }

        slider.addEventListener('mousedown', function(e) {
            isDragging = true;
            e.preventDefault();
        });

        document.addEventListener('mousemove', function(e) {
            if (isDragging) {
                updateSlider(e.clientX);
            }
        });

        document.addEventListener('mouseup', function() {
            isDragging = false;
        });

        slider.addEventListener('touchstart', function(e) {
            isDragging = true;
            e.preventDefault();
        });

        document.addEventListener('touchmove', function(e) {
            if (isDragging && e.touches.length > 0) {
                updateSlider(e.touches[0].clientX);
            }
        });

        document.addEventListener('touchend', function() {
            isDragging = false;
        });

        wrapper.addEventListener('click', function(e) {
            if (e.target !== slider) {
                updateSlider(e.clientX);
            }
        });
    }

    function displayResults(data) {
        document.getElementById('placeholderCard').style.display = 'none';
        document.getElementById('imageCard').style.display = 'block';
        document.getElementById('resultCard').style.display = 'block';

        document.getElementById('buildingCount').textContent = data.statistics.building_count;
        document.getElementById('buildingArea').textContent = data.statistics.total_area.toFixed(2);

        document.getElementById('originalImage').src = data.images.original;
        document.getElementById('maskImage').src = data.images.mask;
        document.getElementById('overlayImage').src = data.images.overlay;

        const compareOriginal = document.getElementById('compareOriginal');
        const compareOverlay = document.getElementById('compareOverlay');
        if (compareOriginal && compareOverlay) {
            compareOriginal.src = data.images.original;
            compareOverlay.src = data.images.overlay;
        }

        document.getElementById('downloadMaskBtn').onclick = function() {
            window.location.href = data.downloads.mask;
        };

        document.getElementById('downloadGeoJSONBtn').onclick = function() {
            window.location.href = data.downloads.geojson;
        };
    }

    function hideResults() {
        document.getElementById('imageCard').style.display = 'none';
        document.getElementById('resultCard').style.display = 'none';
        compareSliderActive = false;
    }

    function showLoading(show) {
        document.getElementById('loadingCard').style.display = show ? 'block' : 'none';
        document.getElementById('submitBtn').disabled = show;
        if (show) {
            document.getElementById('submitBtn').innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>处理中...';
        } else {
            document.getElementById('submitBtn').innerHTML = '<i class="bi bi-play-circle me-2"></i>开始预测';
        }
    }

    function showError(message) {
        const toast = document.getElementById('errorToast');
        const messageEl = document.getElementById('errorMessage');
        messageEl.textContent = message;
        
        const bsToast = new bootstrap.Toast(toast);
        bsToast.show();
    }
});
