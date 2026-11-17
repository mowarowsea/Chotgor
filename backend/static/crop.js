/**
 * 管理UI の画像トリミング（Cropper.js）共通処理。
 *
 * モーダルの HTML は macros.html の ch_crop_modal() で置き、このスクリプトはその後ろで読む
 * （ズームスライダーへの結線を読み込み時に行うため）。Cropper.js 本体は開く時点で読めていればよい。
 *
 * 出力は WebP。PNG で保存すると 1200×400 のバナーが 1 枚 800KB を超え、
 * base64 のまま一覧 API に載るためシナリオ一覧が数 MB になっていた。
 * WebP を書き出せないブラウザでは toBlob / toDataURL が黙って PNG を返すので、
 * ファイル名・MIME は実際に得られた形式から決める。
 */
(function () {
    var WEBP_QUALITY = 0.85;

    /** @type {Cropper|null} */
    var cropper = null;
    /** @type {((canvas: HTMLCanvasElement) => void)|null} */
    var onConfirm = null;
    /** @type {{width: number, height: number}|null} getCroppedCanvas へ渡す出力サイズ */
    var outputSize = null;

    function el(id) { return document.getElementById(id); }

    /**
     * クロップモーダルを開く。
     * @param {File} file 選択された画像ファイル
     * @param {{aspect: number, output?: {width: number, height: number}, title?: string}} opts
     * @param {(canvas: HTMLCanvasElement) => void} callback 確定時に切り抜き canvas を受け取る
     */
    function openCropModal(file, opts, callback) {
        var reader = new FileReader();
        reader.onload = function (ev) {
            var cropImg = el('crop-img');
            cropImg.src = ev.target.result;
            el('crop-modal-title').textContent = opts.title || '画像をトリミング';
            el('crop-modal').style.display = 'flex';

            if (cropper) { cropper.destroy(); cropper = null; }
            onConfirm = callback;
            outputSize = opts.output || null;
            cropper = new Cropper(cropImg, {
                aspectRatio: opts.aspect,
                viewMode: 1,
                dragMode: 'move',
                autoCropArea: 0.85,
                restore: false,
                guides: false,
                center: false,
                highlight: false,
                cropBoxMovable: false,
                cropBoxResizable: false,
                toggleDragModeOnDblclick: false,
                ready: function () {
                    el('crop-zoom-slider').value = 0;
                },
                zoom: function (e) {
                    el('crop-zoom-slider').value = e.detail.ratio;
                },
            });
        };
        reader.readAsDataURL(file);
    }

    function cancelCrop() {
        el('crop-modal').style.display = 'none';
        if (cropper) { cropper.destroy(); cropper = null; }
        onConfirm = null;
        outputSize = null;
    }

    function confirmCrop() {
        if (!cropper) return;
        var canvas = cropper.getCroppedCanvas(outputSize || undefined);
        var cb = onConfirm;
        cancelCrop();
        if (cb) cb(canvas);
    }

    /**
     * 切り抜き canvas を、ファイル入力へ差し込める File に変換する。
     * @param {HTMLCanvasElement} canvas
     * @param {string} baseName 拡張子なしのファイル名（例 'banner'）
     * @param {(file: File, dataUrl: string) => void} callback dataUrl はプレビュー用
     */
    function cropCanvasToFile(canvas, baseName, callback) {
        canvas.toBlob(function (blob) {
            var type = blob.type || 'image/png';
            var ext = type === 'image/webp' ? 'webp' : 'png';
            var file = new File([blob], baseName + '.' + ext, { type: type });
            callback(file, cropCanvasToDataURL(canvas));
        }, 'image/webp', WEBP_QUALITY);
    }

    /** 切り抜き canvas を data URI にする（WebP 非対応なら PNG になる）。 */
    function cropCanvasToDataURL(canvas) {
        return canvas.toDataURL('image/webp', WEBP_QUALITY);
    }

    var slider = el('crop-zoom-slider');
    if (slider) {
        slider.addEventListener('input', function () {
            if (cropper) cropper.zoomTo(parseFloat(this.value));
        });
    }

    // モーダルのボタンが onclick 属性から呼ぶため、グローバルに出す。
    window.openCropModal = openCropModal;
    window.cancelCrop = cancelCrop;
    window.confirmCrop = confirmCrop;
    window.cropCanvasToFile = cropCanvasToFile;
    window.cropCanvasToDataURL = cropCanvasToDataURL;
})();
