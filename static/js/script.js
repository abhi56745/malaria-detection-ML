/**
 * DigiClinics Malaria Screening — Client-side Logic
 *
 * Handles drag-and-drop image upload, form validation,
 * image pre-flight quality checks, progress stepper,
 * and async submission to the Flask backend.
 */

(function () {
    "use strict";

    const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
    const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/jpg"];
    const MIN_DIMENSION = 100; // Minimum 100x100 pixels
    const BLUR_THRESHOLD = 50; // Laplacian variance below this = likely blurry

    // DOM elements
    const form = document.getElementById("screening-form");
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("image-input");
    const placeholder = document.getElementById("upload-placeholder");
    const previewContainer = document.getElementById("upload-preview");
    const previewImage = document.getElementById("preview-image");
    const removeBtn = document.getElementById("remove-image");
    const uploadError = document.getElementById("upload-error");
    const uploadWarnings = document.getElementById("upload-warnings");
    const formError = document.getElementById("form-error");
    const submitBtn = document.getElementById("submit-btn");
    const btnText = submitBtn.querySelector(".btn-text");
    const btnLoading = submitBtn.querySelector(".btn-loading");
    const progressStepper = document.getElementById("progress-stepper");

    let selectedFile = null;

    // ---- Drag & Drop ----

    uploadZone.addEventListener("click", function () {
        if (!selectedFile) fileInput.click();
    });

    uploadZone.addEventListener("dragover", function (e) {
        e.preventDefault();
        uploadZone.classList.add("drag-over");
    });

    uploadZone.addEventListener("dragleave", function () {
        uploadZone.classList.remove("drag-over");
    });

    uploadZone.addEventListener("drop", function (e) {
        e.preventDefault();
        uploadZone.classList.remove("drag-over");
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFile(files[0]);
    });

    fileInput.addEventListener("change", function () {
        if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
    });

    removeBtn.addEventListener("click", function (e) {
        e.stopPropagation();
        clearFile();
    });

    // ---- Image Pre-flight Checks ----

    function computeLaplacianVariance(imageData) {
        // Laplacian kernel convolution on grayscale for blur detection
        var data = imageData.data;
        var w = imageData.width;
        var h = imageData.height;

        // Convert to grayscale array
        var gray = new Float32Array(w * h);
        for (var i = 0; i < w * h; i++) {
            var idx = i * 4;
            gray[i] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        }

        // Apply Laplacian kernel [0,1,0; 1,-4,1; 0,1,0]
        var sum = 0;
        var sumSq = 0;
        var count = 0;
        for (var y = 1; y < h - 1; y++) {
            for (var x = 1; x < w - 1; x++) {
                var lap = -4 * gray[y * w + x]
                    + gray[(y - 1) * w + x]
                    + gray[(y + 1) * w + x]
                    + gray[y * w + (x - 1)]
                    + gray[y * w + (x + 1)];
                sum += lap;
                sumSq += lap * lap;
                count++;
            }
        }

        var mean = sum / count;
        return (sumSq / count) - (mean * mean); // variance
    }

    function runPreflightChecks(file) {
        var warnings = [];
        if (uploadWarnings) uploadWarnings.innerHTML = "";

        return new Promise(function (resolve) {
            var img = new Image();
            img.onload = function () {
                // Dimension check
                if (img.width < MIN_DIMENSION || img.height < MIN_DIMENSION) {
                    warnings.push("Image is very small (" + img.width + "x" + img.height + "px). Minimum recommended: " + MIN_DIMENSION + "x" + MIN_DIMENSION + "px.");
                }

                // Blur detection via canvas
                var canvas = document.createElement("canvas");
                // Downsample for performance (max 300px)
                var scale = Math.min(1, 300 / Math.max(img.width, img.height));
                canvas.width = Math.round(img.width * scale);
                canvas.height = Math.round(img.height * scale);
                var ctx = canvas.getContext("2d");
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                var imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
                var variance = computeLaplacianVariance(imageData);

                if (variance < BLUR_THRESHOLD) {
                    warnings.push("Image may be blurry (sharpness: " + Math.round(variance) + "). A clearer image will improve accuracy.");
                }

                // Display warnings
                if (uploadWarnings && warnings.length > 0) {
                    uploadWarnings.innerHTML = warnings.map(function (w) {
                        return '<div class="upload-warning-item">⚠ ' + w + '</div>';
                    }).join("");
                }

                resolve(warnings);
            };
            img.onerror = function () {
                resolve(warnings); // skip checks if image can't load
            };
            img.src = URL.createObjectURL(file);
        });
    }

    // ---- File Handling ----

    function handleFile(file) {
        uploadError.textContent = "";
        if (uploadWarnings) uploadWarnings.innerHTML = "";

        if (!ALLOWED_TYPES.includes(file.type)) {
            uploadError.textContent = "Invalid file type. Please upload a PNG or JPG image.";
            return;
        }

        if (file.size > MAX_FILE_SIZE) {
            uploadError.textContent = "File too large. Maximum size is 10 MB.";
            return;
        }

        selectedFile = file;
        showPreview(file);
        runPreflightChecks(file);
    }

    function showPreview(file) {
        var reader = new FileReader();
        reader.onload = function (e) {
            previewImage.src = e.target.result;
            placeholder.hidden = true;
            previewContainer.hidden = false;
        };
        reader.readAsDataURL(file);
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = "";
        placeholder.hidden = false;
        previewContainer.hidden = true;
        previewImage.src = "";
        uploadError.textContent = "";
        if (uploadWarnings) uploadWarnings.innerHTML = "";
    }

    // ---- Progress Stepper ----

    var stepperSteps = [
        { id: "step-upload", label: "Uploading Image", delay: 0 },
        { id: "step-preprocess", label: "Preprocessing", delay: 800 },
        { id: "step-ai", label: "AI Analysis", delay: 2000 },
        { id: "step-risk", label: "Risk Scoring", delay: 4000 }
    ];
    var stepperTimers = [];

    function showStepper() {
        if (!progressStepper) return;
        progressStepper.hidden = false;
        // Reset all steps
        stepperSteps.forEach(function (step) {
            var el = document.getElementById(step.id);
            if (el) {
                el.classList.remove("step-active", "step-done");
                el.classList.add("step-pending");
            }
        });
        // Animate steps sequentially
        stepperSteps.forEach(function (step, i) {
            var timer = setTimeout(function () {
                // Mark previous steps as done
                for (var j = 0; j < i; j++) {
                    var prev = document.getElementById(stepperSteps[j].id);
                    if (prev) {
                        prev.classList.remove("step-active");
                        prev.classList.add("step-done");
                    }
                }
                // Mark current as active
                var el = document.getElementById(step.id);
                if (el) {
                    el.classList.remove("step-pending");
                    el.classList.add("step-active");
                }
            }, step.delay);
            stepperTimers.push(timer);
        });
    }

    function hideStepper(success) {
        stepperTimers.forEach(clearTimeout);
        stepperTimers = [];
        if (!progressStepper) return;
        if (success) {
            // Mark all as done briefly
            stepperSteps.forEach(function (step) {
                var el = document.getElementById(step.id);
                if (el) {
                    el.classList.remove("step-active", "step-pending");
                    el.classList.add("step-done");
                }
            });
        }
        setTimeout(function () {
            if (progressStepper) progressStepper.hidden = true;
        }, success ? 500 : 0);
    }

    // ---- Form Submission ----

    form.addEventListener("submit", function (e) {
        e.preventDefault();
        formError.textContent = "";

        // Validate required fields
        var name = document.getElementById("patient_name").value.trim();
        var age = document.getElementById("patient_age").value.trim();

        if (!name) {
            formError.textContent = "Patient name is required.";
            return;
        }

        if (!age || parseInt(age) < 0 || parseInt(age) > 150) {
            formError.textContent = "Please enter a valid age (0–150).";
            return;
        }

        if (!selectedFile) {
            formError.textContent = "Please upload a blood smear image.";
            return;
        }

        // Build FormData
        var formData = new FormData(form);
        // Replace the empty file input with the selected file
        formData.set("image", selectedFile);

        // Show loading state + progress stepper
        setLoading(true);
        showStepper();

        fetch("/predict", {
            method: "POST",
            body: formData,
        })
            .then(function (response) {
                if (!response.ok) {
                    return response.json().then(function (data) {
                        throw new Error(data.error || "Server error. Please try again.");
                    });
                }
                return response.json();
            })
            .then(function (data) {
                if (data.success) {
                    hideStepper(true);
                    // Short delay so user sees all steps complete
                    setTimeout(function () {
                        window.location.href = "/result";
                    }, 600);
                } else {
                    hideStepper(false);
                    formError.textContent = data.error || "An unexpected error occurred.";
                }
            })
            .catch(function (err) {
                hideStepper(false);
                formError.textContent = err.message || "Network error. Please check your connection.";
            })
            .finally(function () {
                setLoading(false);
            });
    });

    function setLoading(loading) {
        submitBtn.disabled = loading;
        btnText.hidden = loading;
        btnLoading.hidden = !loading;
    }
})();
