document.addEventListener("DOMContentLoaded", () => {
  const searchInput = document.getElementById("tableSearch");
  const table = document.getElementById("aggregatedTable");

  if (searchInput && table) {
    searchInput.addEventListener("input", () => {
      const query = searchInput.value.trim().toLowerCase();
      const rows = table.querySelectorAll("tbody tr");

      rows.forEach((row) => {
        const rowText = row.textContent.toLowerCase();
        row.style.display = rowText.includes(query) ? "" : "none";
      });
    });
  }

  // Excel-like column sorting for aggregated results table
  if (table) {
    const headers = table.querySelectorAll("thead th");
    const tbody = table.querySelector("tbody");
    const sortState = {};

    const getCellValue = (row, index) => {
      const cell = row.children[index];
      return cell ? cell.textContent.trim() : "";
    };

    const parseSortableValue = (value) => {
      const normalized = value.replace(/,/g, "");
      const numberValue = Number(normalized);

      if (!Number.isNaN(numberValue) && normalized !== "") {
        return { type: "number", value: numberValue };
      }

      return { type: "string", value: value.toLowerCase() };
    };

    const updateHeaderIndicators = (activeIndex = null, direction = null) => {
      headers.forEach((header, index) => {
        const baseText = header.dataset.baseText || header.textContent.replace(/[↑↓↕]\s*$/, "").trim();
        header.dataset.baseText = baseText;

        if (index === activeIndex) {
          header.textContent = `${baseText} ${direction === "asc" ? "↑" : "↓"}`;
          header.title = `Sorted ${direction === "asc" ? "ascending" : "descending"}. Click to reverse.`;
        } else {
          header.textContent = `${baseText} ↕`;
          header.title = "Click to sort ascending or descending";
        }
      });
    };

    headers.forEach((header, columnIndex) => {
      header.style.cursor = "pointer";
      header.title = "Click to sort ascending or descending";

      header.addEventListener("click", () => {
        const rows = Array.from(tbody.querySelectorAll("tr"));
        const nextDirection = sortState[columnIndex] === "asc" ? "desc" : "asc";
        sortState[columnIndex] = nextDirection;

        rows.sort((rowA, rowB) => {
          const rawA = getCellValue(rowA, columnIndex);
          const rawB = getCellValue(rowB, columnIndex);

          const parsedA = parseSortableValue(rawA);
          const parsedB = parseSortableValue(rawB);

          let comparison = 0;

          if (parsedA.type === "number" && parsedB.type === "number") {
            comparison = parsedA.value - parsedB.value;
          } else {
            comparison = parsedA.value.localeCompare(parsedB.value);
          }

          return nextDirection === "asc" ? comparison : -comparison;
        });

        rows.forEach((row) => tbody.appendChild(row));
        updateHeaderIndicators(columnIndex, nextDirection);
      });
    });
    updateHeaderIndicators();
  }

  const chartCanvas = document.getElementById("toxicityChart");
  const metricSelector = document.getElementById("metricSelector");
  const histogramContainer = document.getElementById("toxicityHistogram");
  const boxPlotContainer = document.getElementById("toxicityBoxPlot");
  const timeSeriesContainer = document.getElementById("toxicityTimeSeries");

  const normalizeLabel = (value) => {
    if (value === undefined || value === null || value === "") {
      return "unknown";
    }

    return String(value)
      .trim()
      .toLowerCase()
      .replace(/[<>]/g, "");
  };

  const normalizeTimeMode = (value) => {
    if (value === undefined || value === null || value === "") {
      return "sequence";
    }
    return String(value).trim().toLowerCase();
  };

  const parseAbsoluteTimeForPlot = (rawValue) => {
    if (rawValue === undefined || rawValue === null || rawValue === "") {
      return null;
    }

    let value = String(rawValue).trim();

    if (!value) {
      return null;
    }

    // Handle pandas format: "2026-04-09 06:23:50.823000+00:00"
    if (value.includes(" ") && !value.includes("T")) {
      value = value.replace(" ", "T");
    }

    // Trim microseconds to milliseconds (JS Date can't handle 6 digits well)
    value = value.replace(/(\.\d{3})\d+/, "$1");

    const parsed = new Date(value);

    if (Number.isNaN(parsed.getTime())) {
      console.warn("Invalid date skipped:", rawValue);
      return null;
    }

    return parsed.toISOString();
  };

  const shouldHideLabelInTimeSeries = (label) => {
    return ["unknown", "bot_name", "bot id"].includes(label);
  };

  const getAbsoluteGapInMinutes = (currentValue, previousValue) => {
    const currentTime = new Date(currentValue).getTime();
    const previousTime = new Date(previousValue).getTime();

    if (Number.isNaN(currentTime) || Number.isNaN(previousTime)) {
      return 0;
    }

    return (currentTime - previousTime) / (1000 * 60);
  };

  const hasBarChartData = chartCanvas && typeof chartData !== "undefined" && Array.isArray(chartData) && chartData.length > 0;
  const hasDetailedData = typeof detailedChartData !== "undefined" && Array.isArray(detailedChartData) && detailedChartData.length > 0;
  const hasTimeSeriesData = typeof timeSeriesData !== "undefined" && Array.isArray(timeSeriesData) && timeSeriesData.length > 0;

  if (!hasBarChartData && !hasDetailedData && !hasTimeSeriesData) {
    return;
  }

  if (hasBarChartData) {
    const entityKey = ["agent_name", "user_id", "entity", "id"].find((key) =>
      chartData.some((row) => row[key] !== undefined && row[key] !== null && row[key] !== "")
    );

    const metricLabels = {
      avg_toxicity: "Average Toxicity",
      avg_severe_toxicity: "Average Severe Toxicity",
      avg_obscene: "Average Obscene",
      avg_threat: "Average Threat",
      avg_insult: "Average Insult",
      avg_identity_attack: "Average Identity Attack",
    };

    const getEntityLabel = (row) => {
      if (entityKey) {
        return row[entityKey];
      }
      const firstKey = Object.keys(row)[0];
      return row[firstKey] ?? "unknown";
    };

    const getColors = (values) => ({
      backgroundColors: values.map((value) => {
        if (value > 0.5) {
          return "rgba(239, 68, 68, 0.7)";
        }
        if (value > 0.2) {
          return "rgba(245, 158, 11, 0.7)";
        }
        return "rgba(34, 197, 94, 0.7)";
      }),
      borderColors: values.map((value) => {
        if (value > 0.5) {
          return "rgba(239, 68, 68, 1)";
        }
        if (value > 0.2) {
          return "rgba(245, 158, 11, 1)";
        }
        return "rgba(34, 197, 94, 1)";
      }),
    });

    const buildDataset = (metricKey) => {
      const sorted = [...chartData].sort(
        (a, b) => Number(b[metricKey] ?? 0) - Number(a[metricKey] ?? 0)
      );

      const labels = sorted.map((row) => getEntityLabel(row));
      const values = sorted.map((row) => Number(row[metricKey] ?? 0));
      const { backgroundColors, borderColors } = getColors(values);

      return { labels, values, backgroundColors, borderColors };
    };

    const initialMetric = metricSelector?.value || "avg_toxicity";
    const initialData = buildDataset(initialMetric);

    const chart = new Chart(chartCanvas, {
      type: "bar",
      data: {
        labels: initialData.labels,
        datasets: [
          {
            label: metricLabels[initialMetric] || initialMetric,
            data: initialData.values,
            backgroundColor: initialData.backgroundColors,
            borderColor: initialData.borderColors,
            borderWidth: 1,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 1,
            ticks: {
              stepSize: 0.1,
            },
          },
        },
        plugins: {
          legend: {
            display: true,
          },
          tooltip: {
            callbacks: {
              label: (context) => `${context.dataset.label}: ${context.parsed.y.toFixed(3)}`,
            },
          },
        },
      },
    });

    if (metricSelector) {
      metricSelector.addEventListener("change", (event) => {
        const selectedMetric = event.target.value;
        const updatedData = buildDataset(selectedMetric);

        chart.data.labels = updatedData.labels;
        chart.data.datasets[0].label = metricLabels[selectedMetric] || selectedMetric;
        chart.data.datasets[0].data = updatedData.values;
        chart.data.datasets[0].backgroundColor = updatedData.backgroundColors;
        chart.data.datasets[0].borderColor = updatedData.borderColors;
        chart.update();
      });
    }
  }

  if (hasDetailedData && typeof Plotly !== "undefined") {
    if (timeSeriesContainer && hasTimeSeriesData) {
      const timeSeriesEntityKey = ["agent_name", "agentName", "user_id", "entity", "id"].find((key) =>
        timeSeriesData.some((row) => row[key] !== undefined && row[key] !== null && row[key] !== "")
      );

      const getTimeSeriesEntityLabel = (row) => {
        if (timeSeriesEntityKey) {
          return normalizeLabel(row[timeSeriesEntityKey]);
        }
        const firstKey = Object.keys(row)[0];
        return normalizeLabel(row[firstKey]);
      };

      const groupedTimeSeries = {};

      timeSeriesData.forEach((row, index) => {
        const label = getTimeSeriesEntityLabel(row);
        if (shouldHideLabelInTimeSeries(label)) {
          return;
        }
        const toxicityValue = Number(row.toxicity_smoothed ?? row.toxicity ?? 0);
        const rawEventTime = row.event_time;
        const timeMode = normalizeTimeMode(row.time_mode);

        if (Number.isNaN(toxicityValue)) {
          return;
        }

        let xValue;
        if (timeMode === "absolute") {
          xValue = parseAbsoluteTimeForPlot(rawEventTime);
          if (!xValue) {
            return;
          }
        } else {
          xValue = Number(rawEventTime);
          if (Number.isNaN(xValue)) {
            xValue = index;
          }
        }

        if (!groupedTimeSeries[label]) {
          groupedTimeSeries[label] = {
            x: [],
            y: [],
            mode: timeMode,
          };
        } else if (groupedTimeSeries[label].mode !== "absolute" && timeMode === "absolute") {
          groupedTimeSeries[label].mode = "absolute";
        }

        groupedTimeSeries[label].x.push(xValue);
        groupedTimeSeries[label].y.push(toxicityValue);
      });

      const RELATIVE_TIME_GAP_THRESHOLD = 8;
      const ABSOLUTE_TIME_GAP_THRESHOLD_MINUTES = 10;
      const timeSeriesEntries = Object.entries(groupedTimeSeries);

      const MAX_TIME_SERIES_AGENTS = 3;

      const rankedTimeSeriesEntries = timeSeriesEntries
        .map(([label, series]) => {
          const peakToxicity = series.y.length > 0 ? Math.max(...series.y) : 0;
          const averageToxicity = series.y.length > 0
            ? series.y.reduce((sum, value) => sum + value, 0) / series.y.length
            : 0;

          return [label, series, peakToxicity, averageToxicity];
        })
        .sort((a, b) => {
          if (b[2] !== a[2]) {
            return b[2] - a[2];
          }
          return b[3] - a[3];
        });

      const selectedTimeSeriesEntries = rankedTimeSeriesEntries
        .slice(0, MAX_TIME_SERIES_AGENTS)
        .map(([label, series]) => [label, series]);

      const hasAbsoluteTimeSeries = selectedTimeSeriesEntries.length > 0 && selectedTimeSeriesEntries.every(([, series]) => series.mode === "absolute");

      const timeSeriesTraces = selectedTimeSeriesEntries.map(([label, series]) => {
        const paired = series.x.map((xValue, idx) => ({ x: xValue, y: series.y[idx] }));
        paired.sort((a, b) => {
          if (series.mode === "absolute") {
            return new Date(a.x) - new Date(b.x);
          }
          return a.x - b.x;
        });

        const xValues = [];
        const yValues = [];

        paired.forEach((point, index) => {
          if (index > 0) {
            const previousPoint = paired[index - 1];
            const gapTooLarge = series.mode === "absolute"
              ? getAbsoluteGapInMinutes(point.x, previousPoint.x) > ABSOLUTE_TIME_GAP_THRESHOLD_MINUTES
              : point.x - previousPoint.x > RELATIVE_TIME_GAP_THRESHOLD;

            if (gapTooLarge) {
              xValues.push(null);
              yValues.push(null);
            }
          }

          xValues.push(point.x);
          yValues.push(point.y);
        });

        return {
          x: xValues,
          y: yValues,
          type: "scatter",
          mode: "lines",
          name: label,
          connectgaps: false,
          line: {
            width: 3,
          },
          marker: {
            size: 4,
            opacity: 0.7,
          },
          hovertemplate: series.mode === "absolute"
            ? `${label}<br>Time: %{x}<br>Toxicity: %{y:.3f}<extra></extra>`
            : `${label}<br>Relative Time: %{x}<br>Toxicity: %{y:.3f}<extra></extra>`,
        };
      });

      if (timeSeriesTraces.length > 0) {
        Plotly.newPlot(
          timeSeriesContainer,
          timeSeriesTraces,
          {
            margin: { t: 70, r: 30, b: 90, l: 70 },
            height: 560,
            paper_bgcolor: "#ffffff",
            plot_bgcolor: "#ffffff",
            title: {
              text: `Showing top ${timeSeriesTraces.length} agents by peak toxicity for readability`,
              x: 0,
              xanchor: "left",
              font: {
                size: 14,
              },
            },
            yaxis: {
              title: "Smoothed Toxicity Score (Rolling Avg)",
              range: [0, 1],
              tickfont: {
                size: 14,
              },
              titlefont: {
                size: 16,
              },
            },
            xaxis: hasAbsoluteTimeSeries
              ? {
                  title: "Time",
                  type: "date",
                  tickfont: {
                    size: 14,
                  },
                  titlefont: {
                    size: 16,
                  },
                }
              : {
                  title: "Relative Time (Older → Newer)",
                  type: "linear",
                  tickfont: {
                    size: 14,
                  },
                  titlefont: {
                    size: 16,
                  },
                },
            legend: {
              orientation: "h",
              y: -0.28,
              font: {
                size: 14,
              },
            },
          },
          {
            responsive: true,
            displaylogo: false,
          }
        );
      }
    }

    const detailedEntityKey = ["agent_name", "agentName", "user_id", "entity", "id"].find((key) =>
      detailedChartData.some((row) => row[key] !== undefined && row[key] !== null && row[key] !== "")
    );

    const getDetailedEntityLabel = (row) => {
      if (detailedEntityKey) {
        return normalizeLabel(row[detailedEntityKey]);
      }
      const firstKey = Object.keys(row)[0];
      return normalizeLabel(row[firstKey]);
    };

    const toxicityValues = detailedChartData
      .map((row) => Number(row.toxicity ?? 0))
      .filter((value) => !Number.isNaN(value));

    if (histogramContainer && toxicityValues.length > 0) {
      Plotly.newPlot(
        histogramContainer,
        [
          {
            x: toxicityValues,
            type: "histogram",
            nbinsx: 20,
            marker: {
              color: "rgba(59, 130, 246, 0.75)",
              line: {
                color: "rgba(37, 99, 235, 1)",
                width: 1,
              },
            },
            hovertemplate: "Toxicity: %{x:.2f}<br>Count: %{y}<extra></extra>",
          },
        ],
        {
          margin: { t: 10, r: 20, b: 50, l: 50 },
          paper_bgcolor: "#ffffff",
          plot_bgcolor: "#ffffff",
          xaxis: {
            title: "Toxicity Score",
            range: [0, 1],
          },
          yaxis: {
            title: "Comment Count",
          },
        },
        { responsive: true }
      );
    }

    if (boxPlotContainer) {
      const grouped = {};

      detailedChartData.forEach((row) => {
        const label = getDetailedEntityLabel(row);
        const value = Number(row.toxicity ?? 0);

        if (!Number.isNaN(value)) {
          if (!grouped[label]) {
            grouped[label] = [];
          }
          grouped[label].push(value);
        }
      });

      const boxPlotTraces = Object.entries(grouped)
        .sort((a, b) => {
          const avgA = a[1].reduce((sum, value) => sum + value, 0) / a[1].length;
          const avgB = b[1].reduce((sum, value) => sum + value, 0) / b[1].length;
          return avgB - avgA;
        })
        .map(([label, values]) => ({
          y: values,
          name: label,
          type: "box",
          boxpoints: "outliers",
          marker: {
            color: "rgba(99, 102, 241, 0.7)",
          },
          line: {
            color: "rgba(79, 70, 229, 1)",
          },
          hovertemplate: `${label}<br>Toxicity: %{y:.3f}<extra></extra>`,
        }));

      if (boxPlotTraces.length > 0) {
        Plotly.newPlot(
          boxPlotContainer,
          boxPlotTraces,
          {
            margin: { t: 10, r: 20, b: 80, l: 50 },
            paper_bgcolor: "#ffffff",
            plot_bgcolor: "#ffffff",
            yaxis: {
              title: "Toxicity Score",
              range: [0, 1],
            },
            xaxis: {
              title: "Entity",
              tickangle: -30,
            },
            showlegend: false,
          },
          { responsive: true }
        );
      }
    }
  }
});