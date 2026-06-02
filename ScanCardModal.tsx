/**
 * ScanCardModal — PoC
 *
 * Opens from the catalog search bar's camera icon.
 * User picks / shoots a card photo → local OCR API → version picker → addCardToPortfolio.
 *
 * Requires the local scanner server:
 *   cd ~/Desktop/bulk-scan-poc && source venv311/bin/activate && python scan_server.py
 */

import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  Image,
  ScrollView,
  ActivityIndicator,
  Alert,
  Platform,
  SafeAreaView,
} from "react-native";
import { useState } from "react";
import * as ImagePicker from "expo-image-picker";
import TextRecognition from "@react-native-ml-kit/text-recognition";
import { Ionicons } from "@expo/vector-icons";
import { AppModal as Modal } from "@/src/components/app/AppModal";
import { AppChrome, Fonts, theme } from "@/src/constants/theme";
import { supabase } from "@/src/lib/supabase";
import {
  addCardToPortfolio,
  assertCanAddPortfolioRow,
} from "@/src/services/card/portfolio";
import type { CatalogCard } from "@/src/types/catalogCard";

// ─── Scanner API ─────────────────────────────────────────────────────────────
const SCANNER_API = Platform.select({
  ios: "http://localhost:8000",
  android: "http://10.0.2.2:8000",
  default: "http://localhost:8000",
});
// Physical device: replace with your Mac's local IP, e.g.:
// const SCANNER_API = "http://10.52.82.128:8000";

// ─── Types ───────────────────────────────────────────────────────────────────
interface CatalogMatch {
  catalog_id: string;
  catalog_name: string;
  catalog_set: string;
  catalog_number: string;
  catalog_image_url: string;
  catalog_price: number | null;
}

interface ScanResult {
  name: string | null;
  confidence: "high" | "medium" | "low" | "none";
  ocr_confidence: number;
  collector_number: string;
  set_code: string;
  catalog_matches: CatalogMatch[];
  needs_confirmation: boolean;
  warning: string | null;
}

function matchToCatalogCard(m: CatalogMatch): CatalogCard {
  return { id: m.catalog_id, name: m.catalog_name, image: m.catalog_image_url, numberLabel: m.catalog_number };
}

// ─── Component ───────────────────────────────────────────────────────────────
interface Props {
  visible: boolean;
  onClose: () => void;
  /** Called after a card is successfully added to the portfolio. */
  onCardAdded?: (catalogId: string, name: string) => void;
}

export function ScanCardModal({ visible, onClose, onCardAdded }: Props) {
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [loading, setLoading]   = useState(false);
  const [adding, setAdding]     = useState(false);
  const [result, setResult]     = useState<ScanResult | null>(null);
  const [selected, setSelected] = useState<CatalogMatch | null>(null);
  const [error, setError]       = useState<string | null>(null);

  function handleClose() {
    setImageUri(null);
    setResult(null);
    setSelected(null);
    setError(null);
    onClose();
  }

  // ── Pick / shoot ───────────────────────────────────────────────────────
  async function pickImage(useCamera: boolean) {
    const { status } = useCamera
      ? await ImagePicker.requestCameraPermissionsAsync()
      : await ImagePicker.requestMediaLibraryPermissionsAsync();

    if (status !== "granted") {
      Alert.alert("Permission required", "Camera / photo library access is needed.");
      return;
    }

    const picked = useCamera
      ? await ImagePicker.launchCameraAsync({ quality: 0.92 })
      : await ImagePicker.launchImageLibraryAsync({ quality: 0.92, mediaTypes: ["images"] });

    if (picked.canceled) return;

    const uri = picked.assets[0].uri;
    setImageUri(uri);
    setResult(null);
    setSelected(null);
    setError(null);
    await runScan(uri);
  }

  // ── Scan ──────────────────────────────────────────────────────────────
  async function runScan(uri: string) {
    setLoading(true);
    try {
      // Run ML Kit text recognition on-device (full resolution, free)
      // Extract the card name from the top portion of the recognized text
      let ocrText = "";
      try {
        const recognized = await TextRecognition.recognize(uri);
        // Take first 3 text blocks — card name is always near the top
        ocrText = recognized.blocks
          .slice(0, 3)
          .map((b) => b.text)
          .join(" ")
          .trim();
      } catch {
        // OCR failure is non-fatal — server will rely on visual matching only
      }

      const form = new FormData();
      form.append("image", { uri, name: "card.jpg", type: "image/jpeg" } as any);
      if (ocrText) form.append("ocr_text", ocrText);

      const resp = await fetch(`${SCANNER_API}/scan`, { method: "POST", body: form });
      if (!resp.ok) throw new Error(`Scanner returned ${resp.status}`);

      const data: ScanResult = await resp.json();
      setResult(data);
      if (data.catalog_matches.length > 0) setSelected(data.catalog_matches[0]);
    } catch (e: any) {
      const isNetwork = e.message?.includes("Network") || e.message?.includes("fetch");
      setError(
        isNetwork
          ? "Cannot reach scanner.\n\nMake sure the local server is running:\npython scan_server.py"
          : (e.message ?? "Unknown error")
      );
    } finally {
      setLoading(false);
    }
  }

  // ── Add to portfolio ──────────────────────────────────────────────────
  async function handleAdd() {
    if (!selected) return;
    setAdding(true);
    try {
      const { data: { user } } = await supabase.auth.getUser();
      if (!user) throw new Error("Not signed in");

      await assertCanAddPortfolioRow(user.id);
      await addCardToPortfolio(user.id, matchToCatalogCard(selected));

      onCardAdded?.(selected.catalog_id, selected.catalog_name);
      Alert.alert(
        "Added to portfolio",
        `${selected.catalog_name} · ${selected.catalog_set} ${selected.catalog_number}`
      );
      handleClose();
    } catch (e: any) {
      Alert.alert("Could not add card", e.message ?? "Unknown error");
    } finally {
      setAdding(false);
    }
  }

  // ── Render ────────────────────────────────────────────────────────────
  return (
    <Modal visible={visible} animationType="slide" presentationStyle="pageSheet" onRequestClose={handleClose}>
      <SafeAreaView style={styles.root}>

        {/* Header */}
        <View style={styles.header}>
          <Text style={styles.headerTitle}>Scan Card</Text>
          <TouchableOpacity onPress={handleClose} hitSlop={12} style={styles.closeBtn}>
            <Ionicons name="close" size={22} color={AppChrome.text} />
          </TouchableOpacity>
        </View>

        <ScrollView style={styles.scroll} contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">

          {/* Shoot / pick buttons */}
          {!imageUri && !loading && (
            <View style={styles.uploadArea}>
              <Ionicons name="card-outline" size={48} color={AppChrome.placeholder} style={{ marginBottom: 12 }} />
              <Text style={styles.uploadTitle}>Point your camera at a card</Text>
              <Text style={styles.uploadSub}>Make sure the card fills the frame</Text>
              <View style={styles.btnRow}>
                <TouchableOpacity style={styles.btnCamera} onPress={() => pickImage(true)}>
                  <Ionicons name="camera" size={18} color="#fff" />
                  <Text style={styles.btnCameraText}>Camera</Text>
                </TouchableOpacity>
                <TouchableOpacity style={styles.btnGallery} onPress={() => pickImage(false)}>
                  <Ionicons name="images-outline" size={18} color={AppChrome.text} />
                  <Text style={styles.btnGalleryText}>Gallery</Text>
                </TouchableOpacity>
              </View>
            </View>
          )}

          {/* Preview + rescan */}
          {imageUri && (
            <View style={styles.previewWrap}>
              <Image source={{ uri: imageUri }} style={styles.preview} resizeMode="contain" />
              <TouchableOpacity style={styles.rescanBtn} onPress={() => pickImage(true)}>
                <Ionicons name="refresh" size={14} color="#fff" />
                <Text style={styles.rescanText}>Rescan</Text>
              </TouchableOpacity>
            </View>
          )}

          {/* Loading */}
          {loading && (
            <View style={styles.loadingBox}>
              <ActivityIndicator size="large" color={theme.primary} />
              <Text style={styles.loadingText}>Reading card…</Text>
            </View>
          )}

          {/* Error */}
          {!!error && (
            <View style={styles.errorBox}>
              <Text style={styles.errorTitle}>⚠ Scan failed</Text>
              <Text style={styles.errorText}>{error}</Text>
            </View>
          )}

          {/* Results */}
          {result && !loading && (
            <View style={styles.resultSection}>

              {/* Name + confidence */}
              <View style={styles.resultHeader}>
                <Text style={styles.cardName}>{result.name ?? "Name unreadable"}</Text>
                <View style={[styles.badge, badgeColor(result.confidence)]}>
                  <Text style={styles.badgeText}>{result.confidence.toUpperCase()}</Text>
                </View>
              </View>

              {(result.collector_number || result.set_code) && (
                <Text style={styles.resultMeta}>
                  {[result.collector_number && `#${result.collector_number}`, result.set_code]
                    .filter(Boolean).join("  ·  ")}
                </Text>
              )}

              {/* Warning */}
              {result.warning && (
                <View style={styles.warningBanner}>
                  <Text style={styles.warningText}>
                    {result.warning === "ocr_failed_holographic"
                      ? "⚡ Holographic card — name unreadable. Showing results by collector number."
                      : result.warning === "ocr_failed"
                      ? "❌ Couldn't read this card. Try better lighting or a closer shot."
                      : "⚠ Low confidence — please verify the match below."}
                  </Text>
                </View>
              )}

              {/* Matches */}
              {result.catalog_matches.length > 0 ? (
                <>
                  <Text style={styles.sectionLabel}>
                    {result.needs_confirmation ? "Select the correct version" : "Best match"}
                  </Text>

                  {result.catalog_matches.map((m, i) => (
                    <TouchableOpacity
                      key={m.catalog_id}
                      style={[styles.matchRow, selected?.catalog_id === m.catalog_id && styles.matchRowSelected]}
                      onPress={() => setSelected(m)}
                      activeOpacity={0.7}
                    >
                      <Image source={{ uri: m.catalog_image_url }} style={styles.thumb} resizeMode="contain" />
                      <View style={styles.matchInfo}>
                        <Text style={styles.matchName}>{m.catalog_name}</Text>
                        <Text style={styles.matchMeta}>{m.catalog_set}</Text>
                        <Text style={styles.matchMeta}>
                          {m.catalog_number}{m.catalog_price != null ? `  ·  $${m.catalog_price}` : ""}
                        </Text>
                      </View>
                      {selected?.catalog_id === m.catalog_id
                        ? <View style={styles.checkCircle}><Text style={styles.checkText}>✓</Text></View>
                        : <Ionicons name="chevron-forward" size={18} color={AppChrome.placeholder} />}
                    </TouchableOpacity>
                  ))}

                  <TouchableOpacity
                    style={[styles.btnAdd, (!selected || adding) && styles.btnDisabled]}
                    onPress={handleAdd}
                    disabled={!selected || adding}
                  >
                    {adding
                      ? <ActivityIndicator size="small" color="#fff" />
                      : <Text style={styles.btnAddText}>Add to Portfolio</Text>}
                  </TouchableOpacity>
                </>
              ) : (
                <View style={styles.noMatchBox}>
                  <Text style={styles.noMatchText}>
                    No catalog match found.{"\n"}
                    {result.collector_number
                      ? `Try searching manually for #${result.collector_number}`
                      : "Try a clearer photo or search manually."}
                  </Text>
                </View>
              )}
            </View>
          )}
        </ScrollView>
      </SafeAreaView>
    </Modal>
  );
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function badgeColor(c: string) {
  if (c === "high")   return { backgroundColor: "#22C55E" };
  if (c === "medium") return { backgroundColor: "#F59E0B" };
  if (c === "low")    return { backgroundColor: "#EF4444" };
  return { backgroundColor: "#9CA3AF" };
}

// ─── Styles ──────────────────────────────────────────────────────────────────
const styles = StyleSheet.create({
  root:         { flex: 1, backgroundColor: AppChrome.background },

  header:       { flexDirection: "row", alignItems: "center", justifyContent: "space-between",
                  paddingHorizontal: 20, paddingVertical: 14,
                  borderBottomWidth: 1, borderBottomColor: AppChrome.cardBorder },
  headerTitle:  { fontSize: 18, fontFamily: Fonts.bold, color: AppChrome.text },
  closeBtn:     { padding: 4 },

  scroll:       { flex: 1 },
  content:      { padding: 20, paddingBottom: 48 },

  uploadArea:   { alignItems: "center", paddingVertical: 40,
                  borderWidth: 1.5, borderColor: AppChrome.cardBorder, borderStyle: "dashed",
                  borderRadius: 16, marginBottom: 4 },
  uploadTitle:  { fontSize: 16, fontFamily: Fonts.semibold, color: AppChrome.text, marginBottom: 4 },
  uploadSub:    { fontSize: 13, fontFamily: Fonts.regular, color: AppChrome.textSecondary, marginBottom: 24 },

  btnRow:       { flexDirection: "row", gap: 10, width: "80%" },
  btnCamera:    { flex: 1, flexDirection: "row", alignItems: "center", justifyContent: "center",
                  gap: 7, backgroundColor: theme.primary,
                  borderRadius: 12, paddingVertical: 13 },
  btnCameraText:{ color: "#fff", fontFamily: Fonts.semibold, fontSize: 15 },
  btnGallery:   { flex: 1, flexDirection: "row", alignItems: "center", justifyContent: "center",
                  gap: 7, backgroundColor: AppChrome.searchBg,
                  borderRadius: 12, paddingVertical: 13,
                  borderWidth: 1, borderColor: AppChrome.cardBorder },
  btnGalleryText:{ color: AppChrome.text, fontFamily: Fonts.semibold, fontSize: 15 },

  previewWrap:  { position: "relative", marginBottom: 20 },
  preview:      { width: "100%", height: 240, borderRadius: 14, backgroundColor: AppChrome.searchBg },
  rescanBtn:    { position: "absolute", bottom: 10, right: 10,
                  flexDirection: "row", alignItems: "center", gap: 5,
                  backgroundColor: "rgba(0,0,0,0.5)", borderRadius: 999,
                  paddingVertical: 6, paddingHorizontal: 12 },
  rescanText:   { color: "#fff", fontFamily: Fonts.semibold, fontSize: 12 },

  loadingBox:   { alignItems: "center", paddingVertical: 32, gap: 10 },
  loadingText:  { fontFamily: Fonts.medium, color: AppChrome.textSecondary, fontSize: 14 },

  errorBox:     { backgroundColor: "#FEF2F2", borderRadius: 12, padding: 16,
                  borderWidth: 1, borderColor: "#FECACA", marginBottom: 4 },
  errorTitle:   { fontFamily: Fonts.semibold, color: "#DC2626", fontSize: 14, marginBottom: 4 },
  errorText:    { fontFamily: Fonts.regular, color: "#7F1D1D", fontSize: 12, lineHeight: 18 },

  resultSection:{ gap: 10 },
  resultHeader: { flexDirection: "row", alignItems: "flex-start", justifyContent: "space-between",
                  gap: 8, flexWrap: "wrap" },
  cardName:     { fontSize: 20, fontFamily: Fonts.bold, color: AppChrome.text, flex: 1 },
  badge:        { paddingHorizontal: 8, paddingVertical: 3, borderRadius: 999, marginTop: 3 },
  badgeText:    { fontSize: 10, fontFamily: Fonts.bold, color: "#fff" },
  resultMeta:   { fontSize: 12, fontFamily: Fonts.regular, color: AppChrome.textSecondary },

  warningBanner:{ backgroundColor: "#FFFBEB", borderRadius: 10, padding: 12,
                  borderWidth: 1, borderColor: "#FDE68A" },
  warningText:  { fontFamily: Fonts.regular, color: "#92400E", fontSize: 12, lineHeight: 18 },

  sectionLabel: { fontSize: 11, fontFamily: Fonts.semibold, color: AppChrome.textSecondary,
                  textTransform: "uppercase", letterSpacing: 0.5 },

  matchRow:     { flexDirection: "row", alignItems: "center", gap: 12,
                  backgroundColor: AppChrome.background,
                  borderRadius: 14, padding: 12,
                  borderWidth: 1.5, borderColor: AppChrome.cardBorder },
  matchRowSelected: { borderColor: theme.primary, backgroundColor: "#FFF5F5" },
  thumb:        { width: 50, height: 70, borderRadius: 5, backgroundColor: AppChrome.searchBg },
  matchInfo:    { flex: 1 },
  matchName:    { fontSize: 15, fontFamily: Fonts.semibold, color: AppChrome.text, marginBottom: 2 },
  matchMeta:    { fontSize: 12, fontFamily: Fonts.regular, color: AppChrome.textSecondary },
  checkCircle:  { width: 26, height: 26, borderRadius: 13, backgroundColor: theme.primary,
                  alignItems: "center", justifyContent: "center" },
  checkText:    { color: "#fff", fontSize: 13, fontFamily: Fonts.bold },

  btnAdd:       { backgroundColor: theme.primary, borderRadius: 14, paddingVertical: 16,
                  alignItems: "center", marginTop: 4 },
  btnDisabled:  { opacity: 0.38 },
  btnAddText:   { color: "#fff", fontFamily: Fonts.semibold, fontSize: 16 },

  noMatchBox:   { backgroundColor: AppChrome.searchBg, borderRadius: 12, padding: 20,
                  borderWidth: 1, borderColor: AppChrome.cardBorder },
  noMatchText:  { fontFamily: Fonts.regular, color: AppChrome.textSecondary,
                  fontSize: 13, lineHeight: 20, textAlign: "center" },
});
