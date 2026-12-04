import dotenv from "dotenv";

// Nạp cấu hình từ file .env (trên Railway sẽ tự động đọc từ Environment Variables)
dotenv.config();

export interface BotConfig {
  port: number;
  geminiApiKey: string;
  geminiModel: string;
  fbPageAccessToken: string;
  fbVerifyToken: string;
  fbAppSecret: string;
  fbGraphApiVersion: string;
  botName: string;
  botPaused: boolean;
  stopAfterPitch: boolean;
  prefixes: string[];
  autoReplyAllInbox: boolean;
  cooldownMs: number;
  simulateTyping: boolean;
  r2MotherImages: string[];
  r2FeedbackImages: string[];
  productExtraInfo: string;
  sessionTtlMs: number;
  handoffTtlMs: number;
  replyStepDelayMs: number;
  requestGapMs: number;
  flowSpacingMs: number;
}

function parseCsvList(raw: string | undefined, lowerCase = false): string[] {
  return (raw ?? "")
    .split(",")
    .map((item) => (lowerCase ? item.trim().toLowerCase() : item.trim()))
    .filter((item) => item.length > 0);
}

const DEFAULT_MOTHER_IMAGES = [
  "https://pub-e0dd847916a240db84541d9a1c506780.r2.dev/chat-auto/before-after.jpg",
  "https://pub-e0dd847916a240db84541d9a1c506780.r2.dev/chat-auto/cot_thao_duoc.jpg",
  "https://pub-e0dd847916a240db84541d9a1c506780.r2.dev/chat-auto/before-after_2.jpg",
];
const DEFAULT_FEEDBACK_IMAGES = [
  "https://pub-e0dd847916a240db84541d9a1c506780.r2.dev/chat-auto/feedback.jpg",
];

const prefixes = parseCsvList(process.env.BOT_PREFIXES, true);
const envMotherImages = parseCsvList(process.env.R2_MOTHER_IMAGES);
const envFeedbackImages = parseCsvList(process.env.R2_FEEDBACK_IMAGES);
const r2MotherImages = envMotherImages.length > 0 ? envMotherImages : DEFAULT_MOTHER_IMAGES;
const r2FeedbackImages = envFeedbackImages.length > 0 ? envFeedbackImages : DEFAULT_FEEDBACK_IMAGES;

const parsedPort = parseInt(process.env.PORT || "3000", 10);
const parsedCooldown = parseInt(process.env.COOLDOWN_MS || "5000", 10);
const parsedSessionTtl = parseInt(process.env.SESSION_TTL_MS || "21600000", 10);
const parsedHandoffTtl = parseInt(process.env.HANDOFF_TTL_MS || "86400000", 10);
const parsedStepDelay = parseInt(process.env.REPLY_STEP_DELAY_MS || "2000", 10);
const parsedRequestGap = parseInt(process.env.REQUEST_GAP_MS || "400", 10);
// Giãn cách tối thiểu giữa 2 phản hồi API của CÙNG 1 khách. Phải lớn hơn Smart Delay đầu luồng Botcake (đang 6s)
// để luồng cũ kịp kiểm tra has_text_1 trước khi luồng mới ghi đè biến. Đặt 0 để tắt.
const parsedFlowSpacing = parseInt(process.env.FLOW_SPACING_MS || "7000", 10);

export const config: BotConfig = {
  port: Number.isFinite(parsedPort) && parsedPort > 0 ? parsedPort : 3000,
  geminiApiKey: process.env.GEMINI_API_KEY || "",
  geminiModel: process.env.GEMINI_MODEL || "gemini-3.5-flash-lite",
  fbPageAccessToken: process.env.FB_PAGE_ACCESS_TOKEN || "",
  fbVerifyToken: process.env.FB_VERIFY_TOKEN || "",
  fbAppSecret: process.env.FB_APP_SECRET || "",
  fbGraphApiVersion: process.env.FB_GRAPH_API_VERSION || "v21.0",
  botName: process.env.BOT_NAME || "Cốt Thảo Dược Phủ Bạc & Kích Mọc Tóc",
  botPaused: process.env.BOT_PAUSED === "true",
  stopAfterPitch: process.env.STOP_AFTER_PITCH !== "false",
  prefixes,
  autoReplyAllInbox: process.env.AUTO_REPLY_ALL_INBOX !== "false",
  cooldownMs: Number.isFinite(parsedCooldown) && parsedCooldown >= 0 ? parsedCooldown : 5000,
  simulateTyping: process.env.SIMULATE_TYPING !== "false",
  r2MotherImages,
  r2FeedbackImages,
  productExtraInfo: (process.env.PRODUCT_EXTRA_INFO || "").trim(),
  sessionTtlMs: Number.isFinite(parsedSessionTtl) && parsedSessionTtl > 0 ? parsedSessionTtl : 21600000,
  handoffTtlMs: Number.isFinite(parsedHandoffTtl) && parsedHandoffTtl > 0 ? parsedHandoffTtl : 86400000,
  replyStepDelayMs: Number.isFinite(parsedStepDelay) && parsedStepDelay >= 0 ? parsedStepDelay : 2000,
  requestGapMs: Number.isFinite(parsedRequestGap) && parsedRequestGap >= 0 ? parsedRequestGap : 400,
  flowSpacingMs: Number.isFinite(parsedFlowSpacing) && parsedFlowSpacing >= 0 ? parsedFlowSpacing : 7000,
};

export function validateConfig(): void {
  if (config.botPaused) {
    console.warn("⏸️  [Config] BOT_PAUSED=true — Bot đang ở chế độ tạm dừng, không trả lời và không gọi AI.");
  }
  if (config.stopAfterPitch) {
    console.log("🛑 [Config] STOP_AFTER_PITCH=true — Bot sẽ tự ngắt sau khi gửi xong bài giới thiệu + ảnh.");
  }
  if (!config.geminiApiKey || config.geminiApiKey === "your_gemini_api_key_here") {
    console.warn("⚠️  [Config] Chưa cấu hình GEMINI_API_KEY. Chức năng tư vấn AI sẽ không hoạt động.");
  }
  if (config.r2MotherImages.length === 0) {
    console.warn("⚠️  [Config] Chưa cấu hình R2_MOTHER_IMAGES. Bot sẽ chỉ gửi chữ, bỏ qua 2 ảnh mẹ dùng 7 ngày.");
  }
  if (config.r2FeedbackImages.length === 0) {
    console.warn("⚠️  [Config] Chưa cấu hình R2_FEEDBACK_IMAGES. Bot sẽ chỉ gửi chữ, bỏ qua ảnh feedback.");
  }
  if (!config.fbPageAccessToken || config.fbPageAccessToken === "your_page_access_token_here") {
    console.warn("ℹ️  [Config] Chưa cấu hình FB_PAGE_ACCESS_TOKEN (bỏ qua nếu chỉ chạy qua Botcake /api/reply).");
  }
  if (!config.fbVerifyToken) {
    console.warn("ℹ️  [Config] Chưa cấu hình FB_VERIFY_TOKEN (bỏ qua nếu chỉ chạy qua Botcake /api/reply).");
  }
  if (!config.fbAppSecret || config.fbAppSecret === "your_app_secret_here") {
    console.warn("ℹ️  [Config] Chưa cấu hình FB_APP_SECRET (bỏ qua nếu chỉ chạy qua Botcake /api/reply).");
  }
}

