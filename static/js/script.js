/* =========================================================
   GlucoSense AI — Global Script
   Dark mode, navbar effects, smooth scroll, counters,
   fade-in reveals, mobile menu, back-to-top, form
   validation, toasts, and page-level UI interactions.

   NOTE: This file is frontend-only. Anywhere real model
   inference is required (prediction results), replace the
   `mockPredict()` / `mockBmi()` calls with a fetch() to the
   Flask API once the backend is connected.
   ========================================================= */

document.addEventListener('DOMContentLoaded', function () {
    initThemeToggle();
    initNavbarScroll();
    initMobileMenuClose();
    initSmoothScroll();
    initFadeUpObserver();
    initCounterAnimation();
    initBackToTop();
    initPredictionForm();
    initBmiForm();
    initActiveNavLink();
    document.getElementById('currentYear') &&
        (document.getElementById('currentYear').textContent = new Date().getFullYear());
});

/* ============ THEME TOGGLE ============ */
function initThemeToggle() {
    const root = document.documentElement;
    const toggleBtn = document.getElementById('themeToggle');
    const icon = document.getElementById('themeIcon');
    if (!toggleBtn) return;

    const stored = getStoredTheme();
    const initialTheme = stored || 'light';
    applyTheme(initialTheme);

    toggleBtn.addEventListener('click', function () {
        const current = root.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        const next = current === 'dark' ? 'light' : 'dark';
        applyTheme(next);
        storeTheme(next);
        showToast(next === 'dark' ? 'Dark mode enabled' : 'Light mode enabled', 'info');
    });

    function applyTheme(theme) {
        root.setAttribute('data-theme', theme);
        if (icon) {
            icon.classList.toggle('bi-moon-stars-fill', theme === 'light');
            icon.classList.toggle('bi-sun-fill', theme === 'dark');
        }
    }
}

/* In-memory theme store (artifact-safe: no localStorage dependency issues in sandboxed previews).
   When deployed normally, this also mirrors to localStorage for persistence across reloads. */
let __gsThemeMemory = null;
function getStoredTheme() {
    try {
        return window.localStorage.getItem('gs-theme') || __gsThemeMemory;
    } catch (e) {
        return __gsThemeMemory;
    }
}
function storeTheme(theme) {
    __gsThemeMemory = theme;
    try { window.localStorage.setItem('gs-theme', theme); } catch (e) { /* ignore */ }
}

/* ============ ACTIVE NAV LINK ============ */
function initActiveNavLink() {
    const links = document.querySelectorAll('.gs-nav-links a');
    if (!links.length) return;
    const current = window.location.pathname.replace(/\/+$/, '') || '/';
    links.forEach(link => {
        const href = (link.getAttribute('href') || '').replace(/\/+$/, '') || '/';
        if (href === current) {
            link.classList.add('active');
        }
    });
}

/* ============ NAVBAR SCROLL EFFECT ============ */
function initNavbarScroll() {
    const navbar = document.getElementById('mainNavbar');
    if (!navbar) return;
    const toggle = () => {
        navbar.classList.toggle('scrolled', window.scrollY > 24);
    };
    toggle();
    window.addEventListener('scroll', toggle, { passive: true });
}

/* ============ CLOSE MOBILE MENU ON LINK CLICK ============ */
function initMobileMenuClose() {
    const collapseEl = document.getElementById('navContent');
    if (!collapseEl) return;
    const links = collapseEl.querySelectorAll('.nav-link');
    links.forEach(link => {
        link.addEventListener('click', () => {
            if (collapseEl.classList.contains('show') && window.bootstrap) {
                const instance = window.bootstrap.Collapse.getOrCreateInstance(collapseEl);
                instance.hide();
            }
        });
    });
}

/* ============ SMOOTH SCROLL FOR ANCHOR LINKS ============ */
function initSmoothScroll() {
    document.querySelectorAll('a[href^="#"]:not([href="#"])').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                e.preventDefault();
                const navHeight = document.getElementById('mainNavbar')?.offsetHeight || 0;
                const top = target.getBoundingClientRect().top + window.scrollY - navHeight - 16;
                window.scrollTo({ top, behavior: 'smooth' });
            }
        });
    });
}

/* ============ FADE-UP SCROLL REVEAL ============ */
function initFadeUpObserver() {
    const items = document.querySelectorAll('.fade-up');
    if (!items.length) return;

    if (!('IntersectionObserver' in window)) {
        items.forEach(el => el.classList.add('in-view'));
        return;
    }

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const delay = parseInt(entry.target.getAttribute('data-delay') || '0', 10);
                setTimeout(() => entry.target.classList.add('in-view'), delay);
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.15, rootMargin: '0px 0px -40px 0px' });

    items.forEach(el => observer.observe(el));
}

/* ============ COUNTER ANIMATION ============ */
function initCounterAnimation() {
    const counters = document.querySelectorAll('[data-count]');
    if (!counters.length) return;

    const animate = (el) => {
        const target = parseFloat(el.getAttribute('data-count'));
        const isDecimal = String(target).includes('.');
        const duration = 1600;
        const start = performance.now();

        function step(now) {
            const progress = Math.min((now - start) / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const value = target * eased;
            el.textContent = isDecimal ? value.toFixed(1) : Math.round(value).toLocaleString();
            if (progress < 1) requestAnimationFrame(step);
            else el.textContent = isDecimal ? target.toFixed(1) : target.toLocaleString();
        }
        requestAnimationFrame(step);
    };

    if (!('IntersectionObserver' in window)) {
        counters.forEach(animate);
        return;
    }

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                animate(entry.target);
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.4 });

    counters.forEach(el => observer.observe(el));
}

/* ============ BACK TO TOP ============ */
function initBackToTop() {
    const btn = document.getElementById('backToTop');
    if (!btn) return;
    window.addEventListener('scroll', () => {
        btn.classList.toggle('visible', window.scrollY > 480);
    }, { passive: true });
    btn.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
}

/* ============ TOAST NOTIFICATIONS ============ */
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    if (!container) return;

    const iconMap = {
        success: 'bi-check-circle-fill text-success',
        error: 'bi-exclamation-triangle-fill text-danger',
        info: 'bi-info-circle-fill text-primary'
    };

    const toastEl = document.createElement('div');
    toastEl.className = 'toast gs-toast align-items-center border-0';
    toastEl.setAttribute('role', 'alert');
    toastEl.innerHTML = `
        <div class="d-flex">
            <div class="toast-body d-flex align-items-center gap-2">
                <i class="bi ${iconMap[type] || iconMap.info}"></i> ${message}
            </div>
            <button type="button" class="btn-close me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
        </div>`;
    container.appendChild(toastEl);

    if (window.bootstrap) {
        const toast = new window.bootstrap.Toast(toastEl, { delay: 3200 });
        toast.show();
        toastEl.addEventListener('hidden.bs.toast', () => toastEl.remove());
    } else {
        setTimeout(() => toastEl.remove(), 3200);
    }
}

/* ============ GENERIC BOOTSTRAP FORM VALIDATION ============ */
function validateForm(form) {
    let valid = true;
    form.querySelectorAll('[required]').forEach(field => {
        const fieldValid = field.checkValidity();
        field.classList.toggle('is-invalid', !fieldValid);
        field.classList.toggle('is-valid', fieldValid);
        if (!fieldValid) valid = false;
    });
    return valid;
}

/* ============ PREDICTION FORM ============ */
/* Real inference now happens server-side in Flask (utils/predictor.py,
   backed by the trained Random Forest model). This handler only adds
   Bootstrap-style validation feedback before letting the form submit
   normally as a POST to /prediction; the result panel further down the
   page is rendered by Jinja from the model's real output. */
function initPredictionForm() {
    const form = document.getElementById('predictionForm');
    if (!form) return;

    const btn = document.getElementById('predictBtn');

    form.addEventListener('submit', function (e) {
        if (!validateForm(form)) {
            e.preventDefault();
            showToast('Please complete all required fields correctly.', 'error');
            return;
        }

        btn.disabled = true;
        const originalHTML = btn.innerHTML;
        btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status"></span>Analyzing…';
        // Form submits normally from here; the server re-renders this
        // page with the prediction result.
    });

    form.addEventListener('input', () => {
        form.querySelectorAll('.is-invalid').forEach(f => {
            if (f.checkValidity()) f.classList.remove('is-invalid');
        });
    });

    // If the server already rendered a result (page reloaded after a
    // POST), scroll it into view for convenience.
    const content = document.getElementById('resultContent');
    if (content && !content.classList.contains('d-none')) {
        content.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}

/* ============ BMI FORM (real client-side calculation) ============ */
function initBmiForm() {
    const form = document.getElementById('bmiForm');
    if (!form) return;

    const btn = document.getElementById('calculateBtn');
    const placeholder = document.getElementById('bmiPlaceholder');
    const content = document.getElementById('bmiContent');
    const bmiValueEl = document.getElementById('bmiValue');
    const marker = document.getElementById('bmiMarker');
    const categoryCard = document.getElementById('bmiCategoryCard');
    const categoryValue = document.getElementById('bmiCategoryValue');
    const recommendationText = document.getElementById('bmiRecommendationText');
    const heightInput = document.getElementById('height');
    const heightUnitLabel = document.querySelector('label[for="height"] .unit-tag');

    // Toggle placeholder/unit text when switching cm vs ft/in
    form.querySelectorAll('input[name="heightUnit"]').forEach(radio => {
        radio.addEventListener('change', () => {
            const isCm = form.querySelector('input[name="heightUnit"]:checked').value === 'cm';
            heightInput.placeholder = isCm ? 'e.g. 172' : 'e.g. 68 (total inches)';
            if (heightUnitLabel) heightUnitLabel.textContent = isCm ? 'cm' : 'in';
        });
    });

    form.addEventListener('submit', function (e) {
        e.preventDefault();

        if (!validateForm(form)) {
            showToast('Please enter valid height and weight.', 'error');
            return;
        }

        const unit = form.querySelector('input[name="heightUnit"]:checked').value;
        let heightCm = parseFloat(heightInput.value);
        if (unit === 'ftin') heightCm = heightCm * 2.54;
        const weightKg = parseFloat(document.getElementById('weight').value);

        btn.disabled = true;
        const originalHTML = btn.innerHTML;
        btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status"></span>Calculating…';

        setTimeout(() => {
            const heightM = heightCm / 100;
            const bmi = weightKg / (heightM * heightM);
            const result = classifyBmi(bmi);

            placeholder.classList.add('d-none');
            content.classList.remove('d-none');

            bmiValueEl.textContent = bmi.toFixed(1);

            const clamped = Math.min(Math.max(bmi, 15), 40);
            const percent = ((clamped - 15) / (40 - 15)) * 100;
            marker.style.left = percent + '%';

            categoryCard.className = 'risk-level-card risk-' + result.riskClass;
            categoryValue.textContent = result.category;
            recommendationText.textContent = result.recommendation;

            btn.disabled = false;
            btn.innerHTML = originalHTML;
            showToast('BMI calculated', 'success');
        }, 500);
    });
}

function classifyBmi(bmi) {
    if (bmi < 18.5) {
        return {
            category: 'Underweight',
            riskClass: 'moderate',
            recommendation: 'Your BMI is below the typical healthy range. A dietitian can help build a plan to reach a healthier weight sustainably.'
        };
    } else if (bmi < 25) {
        return {
            category: 'Normal Weight',
            riskClass: 'low',
            recommendation: 'Your BMI is within the healthy range. Maintain your current activity level and balanced diet.'
        };
    } else if (bmi < 30) {
        return {
            category: 'Overweight',
            riskClass: 'moderate',
            recommendation: 'Your BMI is above the healthy range. Gradual lifestyle changes — diet and regular exercise — can help lower it over time.'
        };
    }
    return {
        category: 'Obese',
        riskClass: 'high',
        recommendation: 'Your BMI indicates a significantly elevated health risk. Consider speaking with a healthcare provider about a structured plan.'
    };
}