(function () {
  const form = document.getElementById('pp-form');
  if (!form) return;

  form.addEventListener('submit', function (e) {
    // ブートストラップ風のHTML5バリデーション
    if (!form.checkValidity()) {
      e.preventDefault();
      e.stopPropagation();
    } else {
      const spinner = document.getElementById('pp-spinner');
      if (spinner) spinner.classList.remove('d-none');
    }
    form.classList.add('was-validated');
  });
})();
