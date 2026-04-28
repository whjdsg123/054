let selectedFiles = [];
let currentBatchId = null;

document.addEventListener('DOMContentLoaded', function() {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('batchFileInput');
    const browseBtn = document.getElementById('browseFilesBtn');
    const clearBtn = document.getElementById('clearFilesBtn');
    const fileList = document.getElementById('fileList');
    const selectedFilesDiv = document.getElementById('selectedFiles');
    const submitBtn = document.getElementById('batchSubmitBtn');
    const thresholdInput = document.getElementById('batchThreshold');
    const thresholdValue = document.getElementById('batchThresholdValue');
    const kernelSizeInput = document.getElementById('batchKernelSize');
    const kernelValue = document.getElementById('batchKernelValue');
    const applyMorphologyCheckbox = document.getElementById('batchApplyMorphology');
    const kernelSizeDiv = document.getElementById('batchKernelSizeDiv');
    const uploadForm = document.getElementById('batchUploadForm');
    const downloadReportBtn = document.getElementById('downloadReportBtn');

    thresholdInput.addEventListener('input', function() {
        thresholdValue.textContent = this.value;
    });

    kernelSizeInput.addEventListener('input', function() {
        kernelValue.textContent = this.value;
    });

    applyMorphologyCheckbox.addEventListener('change', function() {
        kernelSizeDiv.style.display = this.checked ? 'block' : 'none';
    });

    browseBtn.addEventListener('click', function() {
        fileInput.click();
    });

    fileInput.addEventListener('change', function(e) {
        handleFiles(Array.from(e.target.files));
    });

    dropZone.addEventListener('dragover', function(e) {
        e.preventDefault();
        this.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', function(e) {
        e.preventDefault();
        this.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', function(e) {
        e.preventDefault();
        this.classList.remove('dragover');
        
        const files = Array.from(e.dataTransfer.files).filter(file => {
            const ext = file.name.split('.').pop().toLowerCase();
            return ['jpg', 'jpeg', 'png', 'tif', 'tiff'].includes(ext);
        });
        
        handleFiles(files);
    });

    clearBtn.addEventListener('click', function() {
        selectedFiles = [];
        updateFileList();
        fileInput.value = '';
    });

    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        if (selectedFiles.length === 0) {
            showError('请至少选择一个图像文件');
            return;
        }

        document.getElementById('batchProgressCard').style.display = 'block';
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>处理中...';

        const formData = new FormData();
        selectedFiles.forEach((file, index) => {
            formData.append('images', file);
        });
        formData.append('threshold', thresholdInput.value);
        formData.append('apply_morphology', applyMorphologyCheckbox.checked);
        formData.append('kernel_size', kernelSizeInput.value);

        try {
            const progressBar = document.getElementById('batchProgressBar');
            const progressCurrent = document.getElementById('progressCurrent');
            const progressTotal = document.getElementById('progressTotal');
            const currentFileName = document.getElementById('currentFileName');

            progressTotal.textContent = selectedFiles.length;
            progressCurrent.textContent = '0';

            const xhr = new XMLHttpRequest();
            
            xhr.upload.addEventListener('progress', function(e) {
                if (e.lengthComputable) {
                    const percent = (e.loaded / e.total) * 50;
                    progressBar.style.width = percent + '%';
                    progressBar.textContent = Math.round(percent) + '%';
                }
            });

            xhr.onreadystatechange = function() {
                if (xhr.readyState === 4) {
                    let data;
                    try {
                        data = JSON.parse(xhr.responseText);
                    } catch {
                        showError('服务器响应解析失败');
                        resetUploadState();
                        return;
                    }

                    if (xhr.status === 200 && data.success) {
                        currentBatchId = data.batch_id;
                        
                        progressBar.style.width = '100%';
                        progressBar.textContent = '100%';
                        progressCurrent.textContent = selectedFiles.length;
                        currentFileName.textContent = '完成';

                        setTimeout(() => {
                            document.getElementById('batchProgressCard').style.display = 'none';
                            document.getElementById('batchPlaceholderCard').style.display = 'none';
                            displayBatchResults(data);
                        }, 500);
                    } else {
                        showError(data.error || '批量处理失败');
                        resetUploadState();
                    }
                }
            };

            xhr.onerror = function() {
                showError('网络错误');
                resetUploadState();
            };

            xhr.open('POST', '/api/batch/predict', true);
            xhr.send(formData);

        } catch (error) {
            showError('发生错误: ' + error.message);
            resetUploadState();
        }
    });

    function handleFiles(files) {
        const allowedExts = ['jpg', 'jpeg', 'png', 'tif', 'tiff'];
        
        files.forEach(file => {
            const ext = file.name.split('.').pop().toLowerCase();
            if (allowedExts.includes(ext)) {
                const exists = selectedFiles.some(f => f.name === file.name && f.size === file.size);
                if (!exists) {
                    selectedFiles.push(file);
                }
            }
        });

        updateFileList();
    }

    function updateFileList() {
        fileList.innerHTML = '';
        
        if (selectedFiles.length === 0) {
            selectedFilesDiv.style.display = 'none';
            submitBtn.disabled = true;
            return;
        }

        selectedFilesDiv.style.display = 'block';
        submitBtn.disabled = false;

        selectedFiles.forEach((file, index) => {
            const fileItem = document.createElement('div');
            fileItem.className = 'file-item';
            fileItem.innerHTML = `
                <span class="file-item-name" title="${file.name}">${file.name}</span>
                <span class="file-item-remove" data-index="${index}">
                    <i class="bi bi-x-circle"></i>
                </span>
            `;
            
            fileItem.querySelector('.file-item-remove').addEventListener('click', function() {
                const idx = parseInt(this.getAttribute('data-index'));
                selectedFiles.splice(idx, 1);
                updateFileList();
            });
            
            fileList.appendChild(fileItem);
        });
    }

    function resetUploadState() {
        document.getElementById('batchProgressCard').style.display = 'none';
        submitBtn.disabled = selectedFiles.length === 0;
        submitBtn.innerHTML = '<i class="bi bi-play-circle me-2"></i>开始批量处理';
        
        const progressBar = document.getElementById('batchProgressBar');
        progressBar.style.width = '0%';
        progressBar.textContent = '0%';
    }

    function displayBatchResults(data) {
        document.getElementById('batchResultsCard').style.display = 'block';

        document.getElementById('batchTotalImages').textContent = data.statistics.total_images;
        document.getElementById('batchTotalBuildings').textContent = data.statistics.total_buildings;
        document.getElementById('batchTotalArea').textContent = data.statistics.total_area.toFixed(1);
        document.getElementById('batchSuccessCount').textContent = data.results.filter(r => !('error' in r)).length;

        const tbody = document.getElementById('resultsTableBody');
        tbody.innerHTML = '';

        data.results.forEach((result, index) => {
            const tr = document.createElement('tr');
            
            if ('error' in result) {
                tr.innerHTML = `
                    <td>${index + 1}</td>
                    <td class="text-danger">${result.filename}</td>
                    <td class="text-danger">-</td>
                    <td class="text-danger">-</td>
                    <td class="text-danger">处理失败</td>
                `;
            } else {
                tr.innerHTML = `
                    <td>${index + 1}</td>
                    <td>${result.filename}</td>
                    <td>${result.building_count}</td>
                    <td>${result.total_area.toFixed(2)}</td>
                    <td>
                        <button class="btn btn-outline-primary btn-sm view-btn" data-filename="${result.filename}">
                            <i class="bi bi-eye me-1"></i>查看
                        </button>
                    </td>
                `;
            }
            
            tbody.appendChild(tr);
        });

        downloadReportBtn.onclick = function() {
            if (currentBatchId) {
                window.location.href = `/api/batch-download/${currentBatchId}/report`;
            }
        };
    }

    function showError(message) {
        const toast = document.getElementById('errorToast');
        const messageEl = document.getElementById('errorMessage');
        messageEl.textContent = message;
        
        const bsToast = new bootstrap.Toast(toast);
        bsToast.show();
    }
});
