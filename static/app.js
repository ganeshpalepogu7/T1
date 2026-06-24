document.addEventListener('DOMContentLoaded', () => {
    // Tab Navigation
    const navTabs = document.querySelectorAll('.nav-tab');
    const tabContents = document.querySelectorAll('.tab-content');
    
    navTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const target = tab.getAttribute('data-target');
            
            navTabs.forEach(t => t.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            tab.classList.add('active');
            const targetElement = document.getElementById(target);
            if (targetElement) {
                targetElement.classList.add('active');
            }
            
            // If switching to insights, reload stats/charts
            if (target === 'insights-section') {
                loadInsights();
            }
        });
    });

    // Elements
    const plotInput = document.getElementById('plot-input');
    const modelSelect = document.getElementById('model-select');
    const btnPredict = document.getElementById('btn-predict');
    const btnRandom = document.getElementById('btn-random');
    
    const outputPlaceholder = document.getElementById('output-placeholder');
    const outputLoading = document.getElementById('output-loading');
    const outputResults = document.getElementById('output-results');
    const predictedGenreText = document.getElementById('predicted-genre-text');
    
    // Global chart instances
    let probabilityChart = null;
    let genreChart = null;
    let comparisonChart = null;

    // Helper to clear output states
    function showState(state) {
        outputPlaceholder.classList.add('hidden');
        outputLoading.classList.add('hidden');
        outputResults.classList.add('hidden');
        
        if (state === 'placeholder') {
            outputPlaceholder.classList.remove('hidden');
        } else if (state === 'loading') {
            outputLoading.classList.remove('hidden');
        } else if (state === 'results') {
            outputResults.classList.remove('hidden');
        }
    }

    // 1. Predict Genre Action
    btnPredict.addEventListener('click', async () => {
        const text = plotInput.value.trim();
        const model = modelSelect.value;
        
        if (!text) {
            alert('Please enter a movie plot summary to analyze.');
            return;
        }
        
        showState('loading');
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text, model })
            });
            
            const data = await response.json();
            
            if (response.ok) {
                predictedGenreText.textContent = data.predicted_genre.toUpperCase();
                showState('results');
                renderProbabilityChart(data.probabilities);
            } else {
                showState('placeholder');
                alert(data.error || 'An error occurred during prediction. Please make sure the models are trained.');
            }
        } catch (error) {
            console.error('Prediction error:', error);
            showState('placeholder');
            alert('Could not connect to the server API. Check if Flask is running.');
        }
    });

    // 2. Load Random Movie Action
    btnRandom.addEventListener('click', async () => {
        try {
            btnRandom.disabled = true;
            btnRandom.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Loading...';
            
            const response = await fetch('/api/random-movie');
            const data = await response.json();
            
            if (response.ok) {
                plotInput.value = data.description;
                // Add a small alert or hint about the title
                const prevNotice = document.getElementById('random-movie-notice');
                if (prevNotice) prevNotice.remove();
                
                const notice = document.createElement('div');
                notice.id = 'random-movie-notice';
                notice.style.cssText = 'font-size: 13px; color: var(--accent-gold); margin-top: 8px; font-weight: 500;';
                notice.innerHTML = `<i class="fa-solid fa-circle-info"></i> Loaded plot for: <strong>${data.title}</strong> (Actual Genre: ${data.genre})`;
                plotInput.parentNode.appendChild(notice);
                
                // Auto trigger prediction
                btnPredict.click();
            } else {
                alert(data.error || 'Failed to load a random movie plot.');
            }
        } catch (error) {
            console.error('Error fetching random movie:', error);
            alert('Could not fetch a random movie. Is the server running and dataset loaded?');
        } finally {
            btnRandom.disabled = false;
            btnRandom.innerHTML = '<i class="fa-solid fa-shuffle"></i> Random Movie';
        }
    });

    // 3. Render Prediction Probability Chart
    function renderProbabilityChart(probs) {
        const ctx = document.getElementById('probabilityChart').getContext('2d');
        
        const labels = probs.map(p => p.genre);
        const values = probs.map(p => p.probability * 100); // convert to %
        
        if (probabilityChart) {
            probabilityChart.destroy();
        }
        
        probabilityChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Confidence (%)',
                    data: values,
                    backgroundColor: [
                        'rgba(255, 193, 7, 0.85)',
                        'rgba(0, 242, 254, 0.7)',
                        'rgba(79, 172, 254, 0.7)',
                        'rgba(255, 255, 255, 0.15)',
                        'rgba(255, 255, 255, 0.08)'
                    ],
                    borderColor: [
                        '#ffc107',
                        '#00f2fe',
                        '#4facfe',
                        'rgba(255, 255, 255, 0.3)',
                        'rgba(255, 255, 255, 0.15)'
                    ],
                    borderWidth: 1,
                    borderRadius: 4,
                    barThickness: 18
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                return ` ${context.parsed.x.toFixed(1)}%`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        max: 100,
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)',
                        },
                        ticks: {
                            color: '#9ca3af',
                            font: { family: 'Outfit', size: 11 }
                        }
                    },
                    y: {
                        grid: {
                            display: false
                        },
                        ticks: {
                            color: '#f3f4f6',
                            font: { family: 'Outfit', size: 12, weight: 'bold' }
                        }
                    }
                }
            }
        });
    }

    // 4. Load Insights Page Data
    let insightsLoaded = false;
    async function loadInsights() {
        if (insightsLoaded) return; // avoid duplicate calls
        
        try {
            const response = await fetch('/api/stats');
            const data = await response.json();
            
            if (response.ok) {
                // Populate metrics counters
                document.getElementById('stat-train-samples').textContent = data.dataset.train_samples.toLocaleString();
                document.getElementById('stat-test-samples').textContent = data.dataset.test_samples.toLocaleString();
                document.getElementById('stat-genres-count').textContent = data.dataset.genres.length;
                
                // Render charts
                renderGenreDistributionChart(data.dataset.genre_counts);
                renderPerformanceComparisonChart(data.models);
                renderModelMetaInfo(data.models);
                
                insightsLoaded = true;
            } else {
                console.warn('Could not load statistics from backend:', data.error);
            }
        } catch (error) {
            console.error('Error fetching statistics:', error);
        }
    }

    // 5. Render Genre Distribution Chart
    function renderGenreDistributionChart(genreCounts) {
        const ctx = document.getElementById('genreDistributionChart').getContext('2d');
        
        // Sort genres by count descending
        const sortedGenres = Object.entries(genreCounts)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 12); // take top 12 for neat display
            
        const labels = sortedGenres.map(g => g[0].toUpperCase());
        const values = sortedGenres.map(g => g[1]);
        
        if (genreChart) {
            genreChart.destroy();
        }
        
        genreChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: 'rgba(79, 172, 254, 0.45)',
                    borderColor: '#4facfe',
                    borderWidth: 1.5,
                    borderRadius: 4,
                    hoverBackgroundColor: 'rgba(0, 242, 254, 0.6)',
                    hoverBorderColor: '#00f2fe'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.04)' },
                        ticks: {
                            color: '#9ca3af',
                            font: { family: 'Outfit', size: 10 },
                            maxRotation: 45,
                            minRotation: 45
                        }
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: {
                            color: '#9ca3af',
                            font: { family: 'Outfit', size: 11 }
                        }
                    }
                }
            }
        });
    }

    // 6. Render Model Performance Comparison Chart
    function renderPerformanceComparisonChart(modelsData) {
        const ctx = document.getElementById('performanceComparisonChart').getContext('2d');
        
        const labels = Object.keys(modelsData).map(key => modelsData[key].name);
        const accuracyValues = Object.keys(modelsData).map(key => modelsData[key].accuracy * 100);
        const f1Values = Object.keys(modelsData).map(key => modelsData[key].f1_score * 100);
        
        if (comparisonChart) {
            comparisonChart.destroy();
        }
        
        comparisonChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Accuracy (%)',
                        data: accuracyValues,
                        backgroundColor: 'rgba(255, 193, 7, 0.75)',
                        borderColor: '#ffc107',
                        borderWidth: 1,
                        borderRadius: 4
                    },
                    {
                        label: 'Macro F1-Score (%)',
                        data: f1Values,
                        backgroundColor: 'rgba(0, 242, 254, 0.65)',
                        borderColor: '#00f2fe',
                        borderWidth: 1,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: {
                            color: '#f3f4f6',
                            font: { family: 'Outfit', size: 12 }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            color: '#f3f4f6',
                            font: { family: 'Outfit', size: 12, weight: 'bold' }
                        }
                    },
                    y: {
                        beginAtZero: true,
                        max: 100,
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        ticks: {
                            color: '#9ca3af',
                            font: { family: 'Outfit', size: 11 }
                        }
                    }
                }
            }
        });
    }

    // 7. Render Metadata summary
    function renderModelMetaInfo(modelsData) {
        const container = document.getElementById('model-meta-info-container');
        container.innerHTML = '';
        
        Object.keys(modelsData).forEach(key => {
            const m = modelsData[key];
            const div = document.createElement('div');
            div.className = 'meta-block';
            div.innerHTML = `
                <span class="meta-title">${m.name}</span>
                <span class="meta-value">${(m.accuracy * 100).toFixed(1)}% <span>acc</span></span>
            `;
            container.appendChild(div);
        });
    }
});
