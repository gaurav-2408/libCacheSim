#include "comparison_report.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libCacheSim/logging.h"
#include "utils/include/mysys.h"

#define RAW_HEADER                                                            \
  "trace_path,cache_name,model,cache_size,n_req,miss_ratio,byte_miss_ratio," \
  "runtime_sec,throughput_mqps\n"
#define SIDE_BY_SIDE_HEADER                                                   \
  "trace_path,cache_name,cache_size,n_req,"                                   \
  "lightgbm_runs,xgboost_runs,randomforest_runs,hybrid_runs,"                 \
  "lightgbm_miss_ratio_mean,xgboost_miss_ratio_mean,randomforest_miss_ratio_mean,hybrid_miss_ratio_mean," \
  "xgboost_minus_lightgbm_miss_ratio_mean,randomforest_minus_lightgbm_miss_ratio_mean,hybrid_minus_lightgbm_miss_ratio_mean," \
  "lightgbm_byte_miss_ratio_mean,xgboost_byte_miss_ratio_mean,randomforest_byte_miss_ratio_mean,hybrid_byte_miss_ratio_mean," \
  "xgboost_minus_lightgbm_byte_miss_ratio_mean,randomforest_minus_lightgbm_byte_miss_ratio_mean,hybrid_minus_lightgbm_byte_miss_ratio_mean," \
  "lightgbm_runtime_sec_mean,lightgbm_runtime_sec_stddev,"                    \
  "xgboost_runtime_sec_mean,xgboost_runtime_sec_stddev,"                      \
  "randomforest_runtime_sec_mean,randomforest_runtime_sec_stddev,"            \
  "hybrid_runtime_sec_mean,hybrid_runtime_sec_stddev,"                        \
  "xgboost_runtime_ratio_vs_lightgbm_mean,randomforest_runtime_ratio_vs_lightgbm_mean,hybrid_runtime_ratio_vs_lightgbm_mean," \
  "lightgbm_throughput_mqps_mean,lightgbm_throughput_mqps_stddev,"            \
  "xgboost_throughput_mqps_mean,xgboost_throughput_mqps_stddev,"              \
  "randomforest_throughput_mqps_mean,randomforest_throughput_mqps_stddev,"    \
  "hybrid_throughput_mqps_mean,hybrid_throughput_mqps_stddev,"                \
  "xgboost_minus_lightgbm_throughput_mqps_mean,randomforest_minus_lightgbm_throughput_mqps_mean,hybrid_minus_lightgbm_throughput_mqps_mean," \
  "best_miss_model,best_byte_miss_model,fastest_model,highest_throughput_model\n"

typedef struct {
  char trace_path[512];
  char cache_name[256];
  char base_cache_name[256];
  char model[64];
  uint64_t cache_size;
  uint64_t n_req;
  double miss_ratio;
  double byte_miss_ratio;
  double runtime_sec;
  double throughput_mqps;
} comparison_row_t;

typedef struct {
  comparison_row_t *rows;
  size_t size;
  size_t capacity;
} comparison_row_vec_t;

typedef struct {
  uint64_t count;
  double miss_ratio_sum;
  double miss_ratio_sq_sum;
  double byte_miss_ratio_sum;
  double byte_miss_ratio_sq_sum;
  uint64_t runtime_count;
  double runtime_sum;
  double runtime_sq_sum;
  uint64_t throughput_count;
  double throughput_sum;
  double throughput_sq_sum;
} aggregate_stats_t;

typedef struct {
  char trace_path[512];
  char base_cache_name[256];
  uint64_t cache_size;
  uint64_t n_req;
  aggregate_stats_t lightgbm;
  aggregate_stats_t xgboost;
  aggregate_stats_t randomforest;
  aggregate_stats_t hybrid;
} side_by_side_entry_t;

typedef struct {
  side_by_side_entry_t *entries;
  size_t size;
  size_t capacity;
} side_by_side_vec_t;

static int is_three_lcache(const char *cache_name) {
  return strncmp(cache_name, "ThreeLCache", strlen("ThreeLCache")) == 0;
}

static const char *extract_model_name(const char *cache_name) {
  const char *suffix = strrchr(cache_name, '-');
  return suffix == NULL ? "unknown" : suffix + 1;
}

static void ensure_parent_dir(const char *path) {
  char temp[1024];
  char *output_dir = NULL;

  snprintf(temp, sizeof(temp), "%s", path);
  output_dir = rindex(temp, '/');
  if (output_dir != NULL) {
    *output_dir = '\0';
    create_dir(temp);
  }
}

static void ensure_row_capacity(comparison_row_vec_t *rows) {
  if (rows->size < rows->capacity) {
    return;
  }
  size_t new_capacity = rows->capacity == 0 ? 8 : rows->capacity * 2;
  comparison_row_t *new_rows =
      (comparison_row_t *)realloc(rows->rows, new_capacity * sizeof(*new_rows));
  if (new_rows == NULL) {
    ERROR("cannot allocate comparison rows\n");
  }
  rows->rows = new_rows;
  rows->capacity = new_capacity;
}

static void ensure_side_by_side_capacity(side_by_side_vec_t *entries) {
  if (entries->size < entries->capacity) {
    return;
  }
  size_t new_capacity = entries->capacity == 0 ? 8 : entries->capacity * 2;
  side_by_side_entry_t *new_entries = (side_by_side_entry_t *)realloc(
      entries->entries, new_capacity * sizeof(*new_entries));
  if (new_entries == NULL) {
    ERROR("cannot allocate side-by-side entries\n");
  }
  entries->entries = new_entries;
  entries->capacity = new_capacity;
}

static void fill_base_cache_name(comparison_row_t *row) {
  size_t cache_name_len = strlen(row->cache_name);
  size_t model_len = strlen(row->model);
  snprintf(row->base_cache_name, sizeof(row->base_cache_name), "%s",
           row->cache_name);
  if (cache_name_len > model_len + 1 &&
      strcmp(row->cache_name + cache_name_len - model_len, row->model) == 0 &&
      row->cache_name[cache_name_len - model_len - 1] == '-') {
    row->base_cache_name[cache_name_len - model_len - 1] = '\0';
  }
}

static bool parse_comparison_line(const char *line, comparison_row_t *row) {
  int matched = sscanf(line,
                       "\"%511[^\"]\",\"%255[^\"]\",%63[^,],%" SCNu64
                       ",%" SCNu64 ",%lf,%lf,%lf,%lf",
                       row->trace_path, row->cache_name, row->model,
                       &row->cache_size, &row->n_req, &row->miss_ratio,
                       &row->byte_miss_ratio, &row->runtime_sec,
                       &row->throughput_mqps);
  if (matched == 9) {
    if (row->runtime_sec < 0.0) {
      row->runtime_sec = NAN;
    }
    if (row->throughput_mqps < 0.0) {
      row->throughput_mqps = NAN;
    }
    fill_base_cache_name(row);
    return true;
  }

  row->runtime_sec = NAN;
  row->throughput_mqps = NAN;
  matched = sscanf(line,
                   "\"%511[^\"]\",\"%255[^\"]\",%63[^,],%" SCNu64 ",%" SCNu64
                   ",%lf,%lf",
                   row->trace_path, row->cache_name, row->model, &row->cache_size,
                   &row->n_req, &row->miss_ratio, &row->byte_miss_ratio);
  if (matched == 7) {
    fill_base_cache_name(row);
    return true;
  }

  return false;
}

static void load_existing_rows(const char *raw_path, comparison_row_vec_t *rows) {
  FILE *raw_file = fopen(raw_path, "r");
  if (raw_file == NULL) {
    if (errno == ENOENT) {
      return;
    }
    ERROR("cannot open comparison file %s %s\n", raw_path, strerror(errno));
  }

  char line[2048];
  while (fgets(line, sizeof(line), raw_file) != NULL) {
    comparison_row_t row;
    if (strncmp(line, "trace_path,", strlen("trace_path,")) == 0) {
      continue;
    }
    if (!parse_comparison_line(line, &row)) {
      continue;
    }
    ensure_row_capacity(rows);
    rows->rows[rows->size++] = row;
  }

  fclose(raw_file);
}

static void rewrite_raw_file(const char *raw_path, const comparison_row_vec_t *rows) {
  ensure_parent_dir(raw_path);
  FILE *raw_file = fopen(raw_path, "w");
  if (raw_file == NULL) {
    ERROR("cannot rewrite comparison file %s %s\n", raw_path, strerror(errno));
  }

  fputs(RAW_HEADER, raw_file);
  for (size_t i = 0; i < rows->size; ++i) {
    const comparison_row_t *row = &rows->rows[i];
    fprintf(raw_file,
            "\"%s\",\"%s\",%s,%" PRIu64 ",%" PRIu64 ",%.6f,%.6f,%.6f,%.6f\n",
            row->trace_path, row->cache_name, row->model, row->cache_size,
            row->n_req, row->miss_ratio, row->byte_miss_ratio, row->runtime_sec,
            row->throughput_mqps);
  }
  fclose(raw_file);
}

static side_by_side_entry_t *find_or_add_entry(side_by_side_vec_t *entries,
                                               const comparison_row_t *row) {
  for (size_t i = 0; i < entries->size; ++i) {
    side_by_side_entry_t *entry = &entries->entries[i];
    if (strcmp(entry->trace_path, row->trace_path) == 0 &&
        strcmp(entry->base_cache_name, row->base_cache_name) == 0 &&
        entry->cache_size == row->cache_size && entry->n_req == row->n_req) {
      return entry;
    }
  }

  ensure_side_by_side_capacity(entries);
  side_by_side_entry_t *entry = &entries->entries[entries->size++];
  memset(entry, 0, sizeof(*entry));
  snprintf(entry->trace_path, sizeof(entry->trace_path), "%s", row->trace_path);
  snprintf(entry->base_cache_name, sizeof(entry->base_cache_name), "%s",
           row->base_cache_name);
  entry->cache_size = row->cache_size;
  entry->n_req = row->n_req;
  return entry;
}

static void accumulate_stats(aggregate_stats_t *stats, const comparison_row_t *row) {
  stats->count++;
  stats->miss_ratio_sum += row->miss_ratio;
  stats->miss_ratio_sq_sum += row->miss_ratio * row->miss_ratio;
  stats->byte_miss_ratio_sum += row->byte_miss_ratio;
  stats->byte_miss_ratio_sq_sum += row->byte_miss_ratio * row->byte_miss_ratio;
  if (!isnan(row->runtime_sec)) {
    stats->runtime_count++;
    stats->runtime_sum += row->runtime_sec;
    stats->runtime_sq_sum += row->runtime_sec * row->runtime_sec;
  }
  if (!isnan(row->throughput_mqps)) {
    stats->throughput_count++;
    stats->throughput_sum += row->throughput_mqps;
    stats->throughput_sq_sum += row->throughput_mqps * row->throughput_mqps;
  }
}

static void build_side_by_side_rows(const comparison_row_vec_t *rows,
                                    side_by_side_vec_t *entries) {
  for (size_t i = 0; i < rows->size; ++i) {
    const comparison_row_t *row = &rows->rows[i];
    side_by_side_entry_t *entry = find_or_add_entry(entries, row);
    if (strcmp(row->model, "lightgbm") == 0) {
      accumulate_stats(&entry->lightgbm, row);
    } else if (strcmp(row->model, "xgboost") == 0) {
      accumulate_stats(&entry->xgboost, row);
    } else if (strcmp(row->model, "randomforest") == 0) {
      accumulate_stats(&entry->randomforest, row);
    } else if (strcmp(row->model, "hybrid") == 0) {
      accumulate_stats(&entry->hybrid, row);
    }
  }
}

static const char *best_model_by_min(double a, const char *an, double b,
                                     const char *bn, double c, const char *cn,
                                     double d, const char *dn) {
  double best = NAN;
  const char *best_name = "";
  if (!isnan(a)) {
    best = a;
    best_name = an;
  }
  if (!isnan(b) && (isnan(best) || b < best)) {
    best = b;
    best_name = bn;
  }
  if (!isnan(c) && (isnan(best) || c < best)) {
    best = c;
    best_name = cn;
  }
  if (!isnan(d) && (isnan(best) || d < best)) {
    best = d;
    best_name = dn;
  }
  return best_name;
}

static const char *best_model_by_max(double a, const char *an, double b,
                                     const char *bn, double c, const char *cn,
                                     double d, const char *dn) {
  double best = NAN;
  const char *best_name = "";
  if (!isnan(a)) {
    best = a;
    best_name = an;
  }
  if (!isnan(b) && (isnan(best) || b > best)) {
    best = b;
    best_name = bn;
  }
  if (!isnan(c) && (isnan(best) || c > best)) {
    best = c;
    best_name = cn;
  }
  if (!isnan(d) && (isnan(best) || d > best)) {
    best = d;
    best_name = dn;
  }
  return best_name;
}

static double safe_mean(double sum, uint64_t count) {
  if (count == 0) {
    return NAN;
  }
  return sum / (double)count;
}

static double safe_stddev(double sum, double sq_sum, uint64_t count) {
  if (count == 0) {
    return NAN;
  }
  double mean = sum / (double)count;
  double variance = sq_sum / (double)count - mean * mean;
  if (variance < 0.0 && variance > -1e-12) {
    variance = 0.0;
  }
  return variance < 0.0 ? NAN : sqrt(variance);
}

static void write_metric_or_blank(FILE *file, double value) {
  if (isnan(value)) {
    fprintf(file, ",");
  } else {
    fprintf(file, ",%.6f", value);
  }
}

static void rewrite_side_by_side_file(const char *side_path,
                                      const side_by_side_vec_t *entries) {
  ensure_parent_dir(side_path);
  FILE *side_file = fopen(side_path, "w");
  if (side_file == NULL) {
    ERROR("cannot rewrite side-by-side file %s %s\n", side_path,
          strerror(errno));
  }

  fputs(SIDE_BY_SIDE_HEADER, side_file);
  for (size_t i = 0; i < entries->size; ++i) {
    const side_by_side_entry_t *entry = &entries->entries[i];
    double lightgbm_miss_mean =
        safe_mean(entry->lightgbm.miss_ratio_sum, entry->lightgbm.count);
    double xgboost_miss_mean =
        safe_mean(entry->xgboost.miss_ratio_sum, entry->xgboost.count);
    double randomforest_miss_mean =
        safe_mean(entry->randomforest.miss_ratio_sum, entry->randomforest.count);
    double hybrid_miss_mean =
        safe_mean(entry->hybrid.miss_ratio_sum, entry->hybrid.count);
    double lightgbm_byte_miss_mean = safe_mean(entry->lightgbm.byte_miss_ratio_sum,
                                               entry->lightgbm.count);
    double xgboost_byte_miss_mean = safe_mean(entry->xgboost.byte_miss_ratio_sum,
                                              entry->xgboost.count);
    double randomforest_byte_miss_mean = safe_mean(
        entry->randomforest.byte_miss_ratio_sum, entry->randomforest.count);
    double hybrid_byte_miss_mean =
        safe_mean(entry->hybrid.byte_miss_ratio_sum, entry->hybrid.count);
    double lightgbm_runtime_mean =
        safe_mean(entry->lightgbm.runtime_sum, entry->lightgbm.runtime_count);
    double lightgbm_runtime_stddev = safe_stddev(
        entry->lightgbm.runtime_sum, entry->lightgbm.runtime_sq_sum,
        entry->lightgbm.runtime_count);
    double xgboost_runtime_mean =
        safe_mean(entry->xgboost.runtime_sum, entry->xgboost.runtime_count);
    double xgboost_runtime_stddev = safe_stddev(
        entry->xgboost.runtime_sum, entry->xgboost.runtime_sq_sum,
        entry->xgboost.runtime_count);
    double randomforest_runtime_mean = safe_mean(entry->randomforest.runtime_sum,
                                                 entry->randomforest.runtime_count);
    double randomforest_runtime_stddev = safe_stddev(
        entry->randomforest.runtime_sum, entry->randomforest.runtime_sq_sum,
        entry->randomforest.runtime_count);
    double hybrid_runtime_mean =
        safe_mean(entry->hybrid.runtime_sum, entry->hybrid.runtime_count);
    double hybrid_runtime_stddev = safe_stddev(entry->hybrid.runtime_sum,
                                               entry->hybrid.runtime_sq_sum,
                                               entry->hybrid.runtime_count);
    double lightgbm_throughput_mean = safe_mean(entry->lightgbm.throughput_sum,
                                                entry->lightgbm.throughput_count);
    double lightgbm_throughput_stddev = safe_stddev(
        entry->lightgbm.throughput_sum, entry->lightgbm.throughput_sq_sum,
        entry->lightgbm.throughput_count);
    double xgboost_throughput_mean = safe_mean(entry->xgboost.throughput_sum,
                                               entry->xgboost.throughput_count);
    double xgboost_throughput_stddev = safe_stddev(
        entry->xgboost.throughput_sum, entry->xgboost.throughput_sq_sum,
        entry->xgboost.throughput_count);
    double randomforest_throughput_mean = safe_mean(
        entry->randomforest.throughput_sum, entry->randomforest.throughput_count);
    double randomforest_throughput_stddev = safe_stddev(
        entry->randomforest.throughput_sum, entry->randomforest.throughput_sq_sum,
        entry->randomforest.throughput_count);
    double hybrid_throughput_mean =
        safe_mean(entry->hybrid.throughput_sum, entry->hybrid.throughput_count);
    double hybrid_throughput_stddev =
        safe_stddev(entry->hybrid.throughput_sum, entry->hybrid.throughput_sq_sum,
                    entry->hybrid.throughput_count);
    const char *best_miss_model = best_model_by_min(
        lightgbm_miss_mean, "lightgbm", xgboost_miss_mean, "xgboost",
        randomforest_miss_mean, "randomforest", hybrid_miss_mean, "hybrid");
    const char *best_byte_miss_model = best_model_by_min(
        lightgbm_byte_miss_mean, "lightgbm", xgboost_byte_miss_mean, "xgboost",
        randomforest_byte_miss_mean, "randomforest", hybrid_byte_miss_mean,
        "hybrid");
    const char *fastest_model = best_model_by_min(
        lightgbm_runtime_mean, "lightgbm", xgboost_runtime_mean, "xgboost",
        randomforest_runtime_mean, "randomforest", hybrid_runtime_mean, "hybrid");
    const char *highest_throughput_model = best_model_by_max(
        lightgbm_throughput_mean, "lightgbm", xgboost_throughput_mean, "xgboost",
        randomforest_throughput_mean, "randomforest", hybrid_throughput_mean,
        "hybrid");

    fprintf(side_file, "\"%s\",\"%s\",%" PRIu64 ",%" PRIu64, entry->trace_path,
            entry->base_cache_name, entry->cache_size, entry->n_req);
    fprintf(side_file, ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64,
            entry->lightgbm.count, entry->xgboost.count, entry->randomforest.count,
            entry->hybrid.count);

    write_metric_or_blank(side_file, lightgbm_miss_mean);
    write_metric_or_blank(side_file, xgboost_miss_mean);
    write_metric_or_blank(side_file, randomforest_miss_mean);
    write_metric_or_blank(side_file, hybrid_miss_mean);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_miss_mean) && !isnan(xgboost_miss_mean)
                       ? xgboost_miss_mean - lightgbm_miss_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_miss_mean) && !isnan(randomforest_miss_mean)
                       ? randomforest_miss_mean - lightgbm_miss_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_miss_mean) && !isnan(hybrid_miss_mean)
                       ? hybrid_miss_mean - lightgbm_miss_mean
                       : NAN);

    write_metric_or_blank(side_file, lightgbm_byte_miss_mean);
    write_metric_or_blank(side_file, xgboost_byte_miss_mean);
    write_metric_or_blank(side_file, randomforest_byte_miss_mean);
    write_metric_or_blank(side_file, hybrid_byte_miss_mean);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_byte_miss_mean) && !isnan(xgboost_byte_miss_mean)
                       ? xgboost_byte_miss_mean - lightgbm_byte_miss_mean
                       : NAN);
    write_metric_or_blank(
        side_file,
        !isnan(lightgbm_byte_miss_mean) && !isnan(randomforest_byte_miss_mean)
            ? randomforest_byte_miss_mean - lightgbm_byte_miss_mean
            : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_byte_miss_mean) && !isnan(hybrid_byte_miss_mean)
                       ? hybrid_byte_miss_mean - lightgbm_byte_miss_mean
                       : NAN);

    write_metric_or_blank(side_file, lightgbm_runtime_mean);
    write_metric_or_blank(side_file, lightgbm_runtime_stddev);
    write_metric_or_blank(side_file, xgboost_runtime_mean);
    write_metric_or_blank(side_file, xgboost_runtime_stddev);
    write_metric_or_blank(side_file, randomforest_runtime_mean);
    write_metric_or_blank(side_file, randomforest_runtime_stddev);
    write_metric_or_blank(side_file, hybrid_runtime_mean);
    write_metric_or_blank(side_file, hybrid_runtime_stddev);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_runtime_mean) && !isnan(xgboost_runtime_mean) &&
                       lightgbm_runtime_mean > 0.0 && xgboost_runtime_mean > 0.0
                       ? xgboost_runtime_mean / lightgbm_runtime_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_runtime_mean) &&
                       !isnan(randomforest_runtime_mean) &&
                       lightgbm_runtime_mean > 0.0 &&
                       randomforest_runtime_mean > 0.0
                       ? randomforest_runtime_mean / lightgbm_runtime_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_runtime_mean) && !isnan(hybrid_runtime_mean) &&
                       lightgbm_runtime_mean > 0.0 && hybrid_runtime_mean > 0.0
                       ? hybrid_runtime_mean / lightgbm_runtime_mean
                       : NAN);

    write_metric_or_blank(side_file, lightgbm_throughput_mean);
    write_metric_or_blank(side_file, lightgbm_throughput_stddev);
    write_metric_or_blank(side_file, xgboost_throughput_mean);
    write_metric_or_blank(side_file, xgboost_throughput_stddev);
    write_metric_or_blank(side_file, randomforest_throughput_mean);
    write_metric_or_blank(side_file, randomforest_throughput_stddev);
    write_metric_or_blank(side_file, hybrid_throughput_mean);
    write_metric_or_blank(side_file, hybrid_throughput_stddev);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_throughput_mean) &&
                       !isnan(xgboost_throughput_mean)
                       ? xgboost_throughput_mean - lightgbm_throughput_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_throughput_mean) &&
                       !isnan(randomforest_throughput_mean)
                       ? randomforest_throughput_mean - lightgbm_throughput_mean
                       : NAN);
    write_metric_or_blank(
        side_file, !isnan(lightgbm_throughput_mean) && !isnan(hybrid_throughput_mean)
                       ? hybrid_throughput_mean - lightgbm_throughput_mean
                       : NAN);
    fprintf(side_file, ",%s,%s,%s,%s\n", best_miss_model, best_byte_miss_model,
            fastest_model, highest_throughput_model);
  }

  fclose(side_file);
}

void append_three_lcache_comparison(const char *ofilepath, const char *trace_path,
                                    const char *cache_name, uint64_t cache_size,
                                    uint64_t n_req, uint64_t n_req_byte,
                                    uint64_t n_miss, uint64_t n_miss_byte,
                                    double runtime_sec,
                                    double throughput_mqps) {
  comparison_row_vec_t rows = {0};
  side_by_side_vec_t entries = {0};
  comparison_row_t row;
  char raw_path[1024];
  char side_path[1024];

  (void)n_req_byte;
  (void)n_miss_byte;

  if (!is_three_lcache(cache_name)) {
    return;
  }

  snprintf(raw_path, sizeof(raw_path), "%s.3lcache-comparison.csv", ofilepath);
  snprintf(side_path, sizeof(side_path), "%s.3lcache-side-by-side.csv",
           ofilepath);

  load_existing_rows(raw_path, &rows);

  memset(&row, 0, sizeof(row));
  snprintf(row.trace_path, sizeof(row.trace_path), "%s", trace_path);
  snprintf(row.cache_name, sizeof(row.cache_name), "%s", cache_name);
  snprintf(row.model, sizeof(row.model), "%s", extract_model_name(cache_name));
  row.cache_size = cache_size;
  row.n_req = n_req;
  row.miss_ratio = n_req == 0 ? 0.0 : (double)n_miss / (double)n_req;
  row.byte_miss_ratio =
      n_req_byte == 0 ? 0.0 : (double)n_miss_byte / (double)n_req_byte;
  row.runtime_sec = runtime_sec;
  row.throughput_mqps = throughput_mqps;
  fill_base_cache_name(&row);

  ensure_row_capacity(&rows);
  rows.rows[rows.size++] = row;

  rewrite_raw_file(raw_path, &rows);
  build_side_by_side_rows(&rows, &entries);
  rewrite_side_by_side_file(side_path, &entries);

  free(rows.rows);
  free(entries.entries);
}
