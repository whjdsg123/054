let currentResultId = null;
let availableModels = [];
let selectedModel = null;
let detectedBandCount = 0;
let selectedBands = [];

document.addEventListener('DOMContentLoaded', function() {
    const thresholdInput = document.getElementById('threshold');
    const thresholdValue = document.getElementById('thresholdValue');
    const kernelSizeInput = document.getElementById('kernelSize');
    const kernelValue = document.getElementById('kernelValue');
    const applyMorphologyCheckbox = document.getElementById('applyMorphology');
    const kernelSizeDiv = document.getElementById('kernelSizeDiv');
    const uploadForm = document.getElementById('uploadForm');
    const imageTabs = document.getElementById('imageTabs');
    const isMultispectralCheckbox = document.getElementById('isMultispectral');
    const multispectralSettings = document.getElementById('multispectralSettings');
    const scanBandsBtn = document.getElementById('scanBandsBtn');
    const imageInput = document.getElementById('imageInput');
    let compareSliderActive = false;

    loadModels();

    thresholdInput.addEventListener('input', function() {
        thresholdValue.textContent = this.value;
    });

    kernelSizeInput.addEventListener('input', function() {
        kernelValue.textContent = this.value;
    });

    applyMorphologyCheckbox.addEventListener('change', function() {
        kernelSizeDiv.style.display = this.checked ? 'block' : 'none';
    });

    isMultispectralCheckbox.addEventListener('change', function() {
        multispectralSettings.style.display = this.checked ? 'block' : 'none';
    });

    imageInput.addEventListener('change', function() {
        const file = this.files[0];
        if (file) {
            const ext = file.name.split('.').pop().toLowerCase();
            if (['tif', 'tiff'].includes(ext)) {
                isMultispectralCheckbox.checked = true;
                multispectralSettings.style.display = 'block';
            }
        }
    });

    scanBandsBtn.addEventListener('click', function() {
        scanMultispectralBands();
    });

    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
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
        
        const spatialResolution = document.getElementById('spatialResolution').value;
        formData.append('spatial_resolution', spatialResolution);
        
        const isMultispectral = isMultispectralCheckbox.checked;
        formData.append('is_multispectral', isMultispectral);
        
        if (isMultispectral && selectedBands.length > 0) {
            formData.append('selected_bands', selectedBands.join(','));
        }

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

    async function loadModels() {
        try {
            const response = await fetch('/api/models');
            const data = await response.json();
            
            if (data.success) {
                availableModels = data.available_models || [];
                
                const modelList = document.getElementById('modelList');
                const currentModelName = document.getElementById('currentModelName');
                
                if (data.current_model && data.current_model.name) {
                    currentModelName.textContent = data.current_model.name;
                    selectedModel = data.current_model.name;
                } else if (availableModels.length > 0) {
                    currentModelName.textContent = availableModels[0].name;
                    selectedModel = availableModels[0].name;
                } else {
                    currentModelName.textContent = '无可用模型';
                }
                
                modelList.innerHTML = '';
                
                if (availableModels.length === 0) {
                    const li = document.createElement('li');
                    li.innerHTML = '<span class="dropdown-item-text text-muted">暂无训练好的模型</span>';
                    modelList.appendChild(li);
                } else {
                    availableModels.forEach(model => {
                        const li = document.createElement('li');
                        const isActive = model.name === selectedModel;
                        li.innerHTML = `
                            <a class="dropdown-item ${isActive ? 'active' : ''}" 
                               href="#" data-model="${model.name}" data-model-type="${model.type}">
                                <i class="bi ${model.type === 'unet++' ? 'bi-diagram-3' : 'bi-diagram-2'} me-2"></i>
                                ${model.name}
                                <span class="badge bg-secondary ms-2">${model.type}</span>
                            </a>
                        `;
                        li.querySelector('a').addEventListener('click', async function(e) {
                            e.preventDefault();
                            const modelName = this.getAttribute('data-model');
                            await switchModel(modelName);
                        });
                        modelList.appendChild(li);
                    });
                }
            }
        } catch (error) {
            console.error('加载模型列表失败:', error);
        }
    }

    async function switchModel(modelName) {
        try {
            const response = await fetch('/api/models/switch', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ model_name: modelName })
            });

            const data = await response.json();

            if (data.success) {
                selectedModel = modelName;
                document.getElementById('currentModelName').textContent = modelName;
                
                document.querySelectorAll('#modelList .dropdown-item').forEach(item => {
                    item.classList.remove('active');
                    if (item.getAttribute('data-model') === modelName) {
                        item.classList.add('active');
                    }
                });
                
                showSuccess(`已切换到模型: ${modelName}`);
            } else {
                showError(data.error || '切换模型失败');
            }
        } catch (error) {
            showError('切换模型时出错: ' + error.message);
        }
    }

    async function scanMultispectralBands() {
        const file = imageInput.files[0];
        if (!file) {
            showError('请先选择一个图像文件');
            return;
        }

        const formData = new FormData();
        formData.append('image', file);

        try {
            scanBandsBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>扫描中...';
            scanBandsBtn.disabled = true;

            const response = await fetch('/api/multispectral/bands', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.success) {
                detectedBandCount = data.band_info.count;
                document.getElementById('detectedBands').textContent = detectedBandCount;
                document.getElementById('bandSelection').style.display = 'block';
                
                const bandCheckboxes = document.getElementById('bandCheckboxes');
                bandCheckboxes.innerHTML = '';
                
                selectedBands = [];
                
                for (let i = 1; i <= detectedBandCount; i++) {
                    const isChecked = i <= 3;
                    if (isChecked) {
                        selectedBands.push(i);
                    }
                    
                    const col = document.createElement('div');
                    col.className = 'col-4';
                    col.innerHTML = `
                        <div class="form-check">
                            <input class="form-check-input" type="checkbox" 
                                   value="${i}" id="band${i}" ${isChecked ? 'checked' : ''}>
                            <label class="form-check-label" for="band${i}">
                                波段 ${i}
                            </label>
                        </div>
                    `;
                    
                    const checkbox = col.querySelector('input');
                    checkbox.addEventListener('change', function() {
                        if (this.checked) {
                            if (!selectedBands.includes(parseInt(this.value))) {
                                selectedBands.push(parseInt(this.value));
                            }
                        } else {
                            const index = selectedBands.indexOf(parseInt(this.value));
                            if (index > -1) {
                                selectedBands.splice(index, 1);
                            }
                        }
                        selectedBands.sort((a, b) => a - b);
                    });
                    
                    bandCheckboxes.appendChild(col);
                }
                
                showSuccess(`检测到 ${detectedBandCount} 个波段`);
            } else {
                showError(data.error || '扫描波段失败');
            }
        } catch (error) {
            showError('扫描波段时出错: ' + error.message);
        } finally {
            scanBandsBtn.innerHTML = '<i class="bi bi-search me-1"></i>扫描波段';
            scanBandsBtn.disabled = false;
        }
    }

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

    function showSuccess(message) {
        const toast = document.getElementById('successToast');
        const messageEl = document.getElementById('successMessage');
        messageEl.textContent = message;
        
        const bsToast = new bootstrap.Toast(toast);
        bsToast.show();
    }
});
