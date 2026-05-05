const fs = require("fs/promises");
const path = require("path");
const crypto = require("crypto");

const REGION_CODE = "hcm";
const SERVER_URL = "https://api-web.busmap.vn";
const OUTPUT_DIR = process.cwd();
const DETAIL_CONCURRENCY = 8;
const RETRY_LIMIT = 3;

async function fetchText(url) {
  const response = await fetch(url, {
    headers: {
      accept: "application/json, text/plain, */*",
      "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
      referer: `https://map.busmap.vn/${REGION_CODE}`,
      origin: "https://map.busmap.vn",
    },
  });

  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new Error(`HTTP ${response.status} for ${url}${body ? `: ${body.slice(0, 300)}` : ""}`);
  }

  return response.text();
}

function decryptPayload(hexText, key) {
  const hex = JSON.parse(hexText);
  const buffer = Buffer.from(hex, "hex");
  const iv = buffer.subarray(0, 16);
  const ciphertext = buffer.subarray(16);
  const decipher = crypto.createDecipheriv("aes-256-cbc", key, iv);
  let plaintext = decipher.update(ciphertext, undefined, "utf8");
  plaintext += decipher.final("utf8");
  return JSON.parse(plaintext);
}

function csvEscape(value) {
  if (value === null || value === undefined) {
    return "";
  }

  const text = String(value);
  if (/[",\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function toCsv(rows, headers) {
  const lines = [headers.join(",")];
  for (const row of rows) {
    lines.push(headers.map((header) => csvEscape(row[header])).join(","));
  }
  return `${lines.join("\n")}\n`;
}

async function withRetry(task, label) {
  let lastError;
  for (let attempt = 1; attempt <= RETRY_LIMIT; attempt += 1) {
    try {
      return await task();
    } catch (error) {
      lastError = error;
      console.error(`[retry ${attempt}/${RETRY_LIMIT}] ${label}: ${error.message}`);
      await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
    }
  }
  throw lastError;
}

async function runPool(items, limit, worker) {
  const results = new Array(items.length);
  let nextIndex = 0;

  async function runner() {
    while (true) {
      const current = nextIndex;
      nextIndex += 1;
      if (current >= items.length) {
        return;
      }
      results[current] = await worker(items[current], current);
    }
  }

  const runners = Array.from({ length: Math.min(limit, items.length) }, () => runner());
  await Promise.all(runners);
  return results;
}

function buildSummaryRow(route) {
  const stations = Array.isArray(route.stations) ? route.stations : [];
  const outboundStations = stations.filter((station) => station.stationDirection === 0);
  const inboundStations = stations.filter((station) => station.stationDirection === 1);

  return {
    route_id: route.routeId,
    internal_id: route.id,
    region_id: route.regionId,
    route_no: route.routeNo,
    route_name: route.routeName,
    route_type_code: route.routeType,
    route_type_name: route.type,
    operation_time: route.operationTime,
    headway: route.headway,
    time_of_trip_minutes: route.timeOfTrip,
    total_trip: route.totalTrip,
    distance_m: route.distance,
    normal_ticket_num: route.normalTicketNum,
    normal_ticket_text: route.normalTicket,
    student_ticket_num: route.studentTicketNum,
    student_ticket_text: route.studentTicket,
    monthly_ticket_num: route.monthlyTicketNum,
    monthly_ticket_text: route.monthlyTicket,
    orgs: route.orgs,
    outbound_description: route.outBoundDescription,
    inbound_description: route.inBoundDescription,
    total_score: route.totalScore,
    rating_count: route.ratingCount,
    rating_1_count: route.rating1Count,
    rating_2_count: route.rating2Count,
    rating_3_count: route.rating3Count,
    rating_4_count: route.rating4Count,
    rating_5_count: route.rating5Count,
    private_route: route.privateRoute,
    disabled: route.disabled,
    is_internal_route: route.isInternalRoute,
    is_not_subsidized: route.isNotSubsidized,
    color: route.color,
    text_color: route.textColor,
    station_count_total: stations.length,
    station_count_outbound: outboundStations.length,
    station_count_inbound: inboundStations.length,
    route_page_url: `https://map.busmap.vn/${REGION_CODE}/route/${route.routeId}`,
  };
}

function buildStationRows(route) {
  const stations = Array.isArray(route.stations) ? route.stations : [];
  return stations.map((station) => ({
    route_id: route.routeId,
    route_no: route.routeNo,
    route_name: route.routeName,
    station_direction: station.stationDirection,
    station_order: station.stationOrder,
    station_id: station.stationId,
    station_name: station.stationName,
    station_address: station.stationAddress,
    lat: station.lat,
    lng: station.lng,
    station_type: station.stationType,
    path_points: station.pathPoints,
  }));
}

async function main() {
  console.log("Fetching decrypt key...");
  const decryptKey = JSON.parse(
    await fetchText(`${SERVER_URL}/web/public/auth/decrypt_key`)
  );

  console.log(`Fetching route list for ${REGION_CODE}...`);
  const routeListPayload = await fetchText(
    `${SERVER_URL}/web/public/route/list?regionCode=${REGION_CODE}`
  );
  const routeList = decryptPayload(routeListPayload, decryptKey);
  console.log(`Found ${routeList.length} routes.`);

  const routeDetails = await runPool(routeList, DETAIL_CONCURRENCY, async (route, index) => {
    const label = `route ${route.routeId} (${index + 1}/${routeList.length})`;
    const detail = await withRetry(async () => {
      const payload = await fetchText(
        `${SERVER_URL}/web/public/route/detail?routeId=${route.routeId}&regionCode=${REGION_CODE}`
      );
      return decryptPayload(payload, decryptKey);
    }, label);

    console.log(`Fetched ${label}`);
    return detail;
  });

  const summaryRows = routeDetails.map(buildSummaryRow);
  const stationRows = routeDetails.flatMap(buildStationRows);

  const fullJsonPath = path.join(OUTPUT_DIR, "busmap_hcm_routes_full.json");
  const summaryCsvPath = path.join(OUTPUT_DIR, "busmap_hcm_routes_summary.csv");
  const stationsCsvPath = path.join(OUTPUT_DIR, "busmap_hcm_route_stations.csv");
  const utf8Bom = "\ufeff";

  await fs.writeFile(fullJsonPath, JSON.stringify(routeDetails, null, 2), "utf8");
  await fs.writeFile(
    summaryCsvPath,
    utf8Bom + toCsv(summaryRows, [
      "route_id",
      "internal_id",
      "region_id",
      "route_no",
      "route_name",
      "route_type_code",
      "route_type_name",
      "operation_time",
      "headway",
      "time_of_trip_minutes",
      "total_trip",
      "distance_m",
      "normal_ticket_num",
      "normal_ticket_text",
      "student_ticket_num",
      "student_ticket_text",
      "monthly_ticket_num",
      "monthly_ticket_text",
      "orgs",
      "outbound_description",
      "inbound_description",
      "total_score",
      "rating_count",
      "rating_1_count",
      "rating_2_count",
      "rating_3_count",
      "rating_4_count",
      "rating_5_count",
      "private_route",
      "disabled",
      "is_internal_route",
      "is_not_subsidized",
      "color",
      "text_color",
      "station_count_total",
      "station_count_outbound",
      "station_count_inbound",
      "route_page_url",
    ]),
    "utf8"
  );
  await fs.writeFile(
    stationsCsvPath,
    utf8Bom + toCsv(stationRows, [
      "route_id",
      "route_no",
      "route_name",
      "station_direction",
      "station_order",
      "station_id",
      "station_name",
      "station_address",
      "lat",
      "lng",
      "station_type",
      "path_points",
    ]),
    "utf8"
  );

  console.log("Done.");
  console.log(`Routes JSON: ${fullJsonPath}`);
  console.log(`Route summary CSV: ${summaryCsvPath}`);
  console.log(`Route stations CSV: ${stationsCsvPath}`);
  console.log(`Total routes: ${routeDetails.length}`);
  console.log(`Total station rows: ${stationRows.length}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
