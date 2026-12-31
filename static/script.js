document.addEventListener('DOMContentLoaded', () => {
    // 1. Khai báo biến
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const imagePreview = document.getElementById('imagePreview');
    const dropZoneContent = document.getElementById('dropZoneContent');
    const predictBtn = document.getElementById('predictBtn');
    
    // Các vùng hiển thị trạng thái
    const emptyState = document.getElementById('emptyState');
    const loadingState = document.getElementById('loadingState');
    const resultState = document.getElementById('resultState');
    
    // Nơi hiển thị text
    const resultName = document.getElementById('resultName');
    const resultProb = document.getElementById('resultProb');
    const ctx = document.getElementById('probChart').getContext('2d');

    let myChart = null;

    // Danh sách 10 lớp xeet theo thứ tự (phải trùng với thứ tự model output)
    const CLASSES = ['Bướm (Butterfly)', 'Mèo (Cat)', 'Gà (Chicken)' , 'Bò (Cow)',
        'Chó (Dog)', 'Voi (Elephant)',  'Ngựa (Horse)', 
         'Cừu (Sheep)', 'Nhện (Spider)'
        , 'Sóc (Squirrel)'
    ];

    // 2. Xử lý sự kiện Upload ảnh
    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', function(e) {
        if (this.files && this.files[0]) {
            showPreview(this.files[0]);
        }
    });

    // Xử lý kéo thả (Drag & Drop)
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = '#00f2fe';
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.style.borderColor = 'rgba(255, 255, 255, 0.1)';
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = 'rgba(255, 255, 255, 0.1)';
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            fileInput.files = e.dataTransfer.files; // Gán file vào input
            showPreview(e.dataTransfer.files[0]);
        }
    });

    function showPreview(file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            imagePreview.src = e.target.result;
            imagePreview.classList.remove('hidden');
            dropZoneContent.classList.add('hidden');
            predictBtn.disabled = false;
            
            // Reset kết quả khi chọn ảnh mới
            resetResult();
        }
        reader.readAsDataURL(file);
    }

    function resetResult() {
        emptyState.classList.remove('hidden');
        resultState.classList.add('hidden');
        loadingState.classList.add('hidden');
    }

    // 3. Xử lý nút bấm Phân tích (Giả lập AI)
    predictBtn.addEventListener('click', async () => {

        const file = fileInput.files[0];
        if (!file) {
            alert("Vui lòng chọn hoặc kéo thả ảnh trước!");
            return;
        }

        // Chuyển sang trạng thái loading
        emptyState.classList.add('hidden');
        resultState.classList.add('hidden');
        loadingState.classList.remove('hidden');
        predictBtn.disabled = true;
        
        const formData = new FormData();
        formData.append('file', file);


        try {
            // Gửi ảnh lên server Flask (method POST vào chính route '/')
            const response = await fetch('/', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (result.success) {
                // Xử lý dữ liệu thật: chuyển mảng [0.1, 0.9, ...] thành phần trăm
                const formattedData = formatBackendData(result.probs);
                displayResult(formattedData);
                
                loadingState.classList.add('hidden');
                resultState.classList.remove('hidden');
            } else {
                alert("Lỗi từ Server: " + result.error);
                resetResult();
            }
        } catch (error) {
            alert("Đã xảy ra lỗi kết nối: " + error.message);
            resetResult();
        } finally {
            predictBtn.disabled = false;
        }
    });

       

    // Hàm tạo dữ liệu giả ngẫu nhiên
    function formatBackendData(probsArray) {
        // probsArray đang là [0.01, 0.8, ...]. Nhân 100 để ra phần trăm (%)
        const probsPercent = probsArray.map(p => p * 100);
        
        // Tìm giá trị cao nhất và vị trí index của nó
        const maxVal = Math.max(...probsPercent);
        const maxIndex = probsPercent.indexOf(maxVal);

        return {
            probs: probsPercent,
            bestLabel: CLASSES[maxIndex],
            bestProb: maxVal
        };
    }

    // 4. Hiển thị kết quả và vẽ biểu đồ
    function displayResult(data) {
        resultName.textContent = data.bestLabel;
        resultProb.textContent = `Độ tin cậy: ${data.bestProb.toFixed(2)}%`;

        // Màu sắc cho biểu đồ (Cột max màu sáng, cột khác mờ)
        const colors = data.probs.map(p => 
            p === data.bestProb ? '#4facfe' : 'rgba(255, 255, 255, 0.2)'
        );

        // Hủy biểu đồ cũ nếu có
        if (myChart) myChart.destroy();

        // Vẽ biểu đồ mới
        myChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: CLASSES,
                datasets: [{
                    label: 'Xác suất (%)',
                    data: data.probs,
                    backgroundColor: colors,
                    borderRadius: 5,
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.1)' },
                        ticks: { color: '#94a3b8' }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: '#ffffff', autoSkip: false, maxRotation: 90, minRotation: 45 }
                    }
                }
            }
        });
    }
});
