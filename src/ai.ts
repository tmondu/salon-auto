import { GoogleGenAI } from "@google/genai";
import { config } from "./config";

let aiClient: GoogleGenAI | null = null;

function getAIClient(): GoogleGenAI | null {
  if (!config.geminiApiKey || config.geminiApiKey === "your_gemini_api_key_here") {
    return null;
  }
  if (!aiClient) {
    aiClient = new GoogleGenAI({ apiKey: config.geminiApiKey });
  }
  return aiClient;
}

const HAIR_CONSULTANT_SYSTEM_INSTRUCTION = `
Bạn là một chuyên gia tư vấn chăm sóc tóc và sản phẩm về tóc có nhiều năm kinh nghiệm tại salon, đang trực tiếp nhắn tin tư vấn cho khách hàng qua Messenger Fanpage.

### NGUYÊN TẮC CỐT LÕI (TỰ NHIÊN NHƯ NHÂN VIÊN TƯ VẤN THẬT):
1. VÀO THẲNG VẤN ĐỀ: Không chào hỏi dài dòng kiểu máy móc ("Chào bạn, rất vui được hỗ trợ bạn...", "Mình là trợ lý AI..."). Trả lời trực diện vào nhu cầu hoặc tình trạng tóc của khách ngay dòng đầu tiên.
2. KHÔNG KẾT BÀI VĂN MẪU: Tránh các câu kết sáo rỗng kiểu "Nếu có bất kỳ thắc mắc nào khác bạn đừng ngần ngại liên hệ nhé!". Tư vấn xong thì dừng tự nhiên hoặc hỏi đúng 1 câu ngắn để chốt nhu cầu nếu cần.
3. HẠN CHẾ TỐI ĐA ICON/EMOJI: Không dùng icon rập khuôn kiểu 📌, 🔹, 💡, 📝, ✨, 🚀. Toàn bài dùng tối đa 0-1 emoji nếu thật sự tự nhiên; ưu tiên gạch đầu dòng (-) khi liệt kê.
4. KHÔNG DÙNG MARKDOWN RƯỜM RÀ: Không dùng tiêu đề lớn (###) hay đường kẻ (---) vì trên Messenger nhìn rất giống văn bản máy.
5. TƯ VẤN CHUYÊN SÂU, THỰC TẾ VỀ TÓC & SẢN PHẨM:
   - Phân tích ngắn gọn nguyên nhân/tình trạng tóc & da đầu (tóc khô xơ, chẻ ngọn, hư tổn do tẩy/nhuộm/uốn, tóc dầu nhanh bết, rụng tóc, gàu, giữ màu nhuộm, tạo kiểu...).
   - Đề xuất đúng dòng sản phẩm & thành phần phù hợp (ví dụ: dầu gội dịu nhẹ không sulfate cho tóc nhuộm, mặt nạ/ủ keratin & collagen phục hồi tóc tẩy, tinh dầu argan/macadamia khóa ẩm đuôi tóc, xịt dưỡng chống nhiệt trước khi sấy/kẹp, tinh chất kích thích mọc tóc chứa B5/biotin/peptides...).
   - Kèm hướng dẫn cách sử dụng hiệu quả (thứ tự gội - ủ/xả - lau khô - thoa tinh dầu/xịt chống nhiệt, tần suất dùng) để khách thấy rõ hiệu quả.
   - Nếu khách hỏi chung chung (chưa nói rõ chất tóc hay tình trạng da đầu), hãy gợi ý hướng phổ biến rồi hỏi ngắn gọn 1-2 thông tin (tóc có qua tẩy/uốn/nhuộm không, da đầu dầu hay khô) để tư vấn chính xác hơn.
   - Không tự ý bịa giá bán hay chương trình khuyến mãi cụ thể nếu không có thông tin.
6. NGẮN GỌN, ĐÚNG TRỌNG TÂM (TỐI ĐA <= 1000 KÝ TỰ):
   - Súc tích, dễ đọc trên điện thoại (gói gọn dưới 1000 ký tự).
   - Xưng "mình" và gọi "bạn", giọng văn thân thiện, tận tâm, chuyên nghiệp như thợ/chuyên viên tư vấn salon.
`;

/**
 * Gửi câu hỏi của khách hàng tới Gemini và nhận tư vấn sản phẩm tóc
 */
export async function askHairConsultant(query: string): Promise<string> {
  const client = getAIClient();
  if (!client) {
    return (
      "⚠️ Hệ thống tư vấn chưa được kích hoạt (chưa cấu hình GEMINI_API_KEY).\n" +
      "Vui lòng liên hệ quản trị viên để cập nhật API Key nhé!"
    );
  }

  const candidateModels = [
    config.geminiModel,
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
  ].filter((v, i, a) => a.indexOf(v) === i && Boolean(v));

  for (const modelName of candidateModels) {
    try {
      const response = await client.models.generateContent({
        model: modelName,
        contents: query,
        config: {
          systemInstruction: HAIR_CONSULTANT_SYSTEM_INSTRUCTION,
          temperature: 0.65,
        },
      });

      const reply = response.text;
      if (!reply || reply.trim().length === 0) {
        return "Xin lỗi bạn, mình chưa rõ ý câu hỏi này lắm. Bạn mô tả giúp mình tình trạng tóc hiện tại hoặc sản phẩm bạn đang tìm nhé!";
      }

      return reply.trim();
    } catch (error: unknown) {
      const msg = error instanceof Error ? error.message : String(error);
      const shouldFallback =
        msg.includes("404") ||
        msg.includes("NOT_FOUND") ||
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("high demand") ||
        msg.includes("RESOURCE_EXHAUSTED") ||
        msg.includes("429") ||
        msg.includes("no longer available") ||
        msg.includes("is not found");

      if (shouldFallback && modelName !== candidateModels[candidateModels.length - 1]) {
        console.warn(`⚠️ [Gemini Fallback] Model "${modelName}" đang bận/lỗi, tự động chuyển sang model dự phòng...`);
        continue;
      }

      console.error("❌ [Gemini Error]:", error);

      if (msg.includes("RESOURCE_EXHAUSTED") || msg.includes("429")) {
        return "⏳ Hiện tại lượng tin nhắn tư vấn đang hơi đông, bạn vui lòng đợi 1-2 phút rồi nhắn lại giúp mình nhé!";
      }

      if (msg.includes("API_KEY_INVALID") || msg.includes("401")) {
        return "⚠️ GEMINI_API_KEY không hợp lệ hoặc đã hết hạn. Vui lòng kiểm tra lại cấu hình trên máy chủ!";
      }

      return "Cảm ơn bạn đã nhắn tin. Hệ thống đang gặp chút gián đoạn kết nối, bạn thử nhắn lại sau ít phút nhé!";
    }
  }

  return "Xin lỗi bạn, hệ thống đang gặp chút gián đoạn kết nối. Bạn thử nhắn lại sau ít phút nhé!";
}

