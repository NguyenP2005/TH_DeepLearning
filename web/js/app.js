document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    // Giao diện: Đổi trạng thái nút bấm thành Loading
    const submitBtn = document.getElementById('submitBtn');
    const originalBtnHTML = submitBtn.innerHTML;
    submitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Đang xử lý dữ liệu...';
    submitBtn.disabled = true;

    // Ẩn bảng kết quả cũ (nếu có)
    const resultBox = document.getElementById('resultBox');
    resultBox.classList.add('hidden');
    
    // Thu thập dữ liệu từ Form
    const requestData = {
        gender: parseInt(document.getElementById('gender').value),
        age: parseFloat(document.getElementById('age').value),
        hypertension: parseInt(document.getElementById('hypertension').value),
        heart_disease: parseInt(document.getElementById('heart_disease').value),
        smoking_history: parseInt(document.getElementById('smoking_history').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        HbA1c_level: parseFloat(document.getElementById('HbA1c_level').value),
        blood_glucose_level: parseFloat(document.getElementById('blood_glucose_level').value)
    };

    try {
        // Gọi API FastAPI
        const response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestData)
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const result = await response.json();
        
        // Cập nhật giao diện UI với kết quả
        const resultText = document.getElementById('resultText');
        const probText = document.getElementById('probText');
        const statusIcon = document.getElementById('statusIcon');

        // Xóa class cũ
        resultBox.classList.remove('hidden', 'danger', 'safe');
        
        resultText.innerText = result.prediction;
        probText.innerText = result.probability;

        // Tùy biến màu sắc và icon theo kết quả
        if (result.is_danger) {
            resultBox.classList.add('danger');
            statusIcon.className = 'fa-solid fa-triangle-exclamation'; // Icon cảnh báo
        } else {
            resultBox.classList.add('safe');
            statusIcon.className = 'fa-solid fa-shield-check'; // Icon an toàn
        }

    } catch (error) {
        alert("Lỗi kết nối đến máy chủ AI. Đảm bảo bạn đã chạy file src/main.py!");
        console.error(error);
    } finally {
        // Phục hồi lại trạng thái ban đầu của nút bấm
        submitBtn.innerHTML = originalBtnHTML;
        submitBtn.disabled = false;
    }
});