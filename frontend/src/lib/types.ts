/**
 * TypeScript interfaces mirroring the FastAPI Pydantic schemas.
 * Keep in sync with: src/api/schemas/{chat,conversations,cellar,shopping_list,taste_profile,wines}.py
 */

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

export type AgentMode = "intelligent" | "rag_only";

export type ModelProvider = "cloud";

export type ThreadAction = "append" | "replace_last";

export interface ChatMessage {
  role: "human" | "ai";
  content: string;
}

export interface ChatRequest {
  message: string;
  display_message?: string | null;
  agent_mode?: AgentMode;
  model_provider?: ModelProvider;
  message_history?: ChatMessage[];
  enable_rag?: boolean;
  n_results?: number | null;
  thread_id?: string | null;
  thread_action?: ThreadAction;
  conversation_id?: string | null;
  operation_id?: string | null;
  expected_version?: number | null;
}

export interface Source {
  kind?: "document" | "cellar" | "tasting_history" | "user_provided";
  name: string;
  page: number | null;
  relevance: number | null;
}

export interface WebSource {
  title: string;
  url: string;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  web_sources: WebSource[];
  agent_mode: AgentMode;
  model_provider?: ModelProvider;
  error: string | null;
  trace_id?: string | null;
  thread_id?: string | null;
  conversation_id?: string | null;
  operation_id?: string | null;
  turn_sequence?: number | null;
  conversation_version?: number | null;
}

export type ToolProgressStatus = "started" | "completed" | "failed";

export interface ToolProgressStreamEvent {
  type: "tool_progress";
  invocation_id: number;
  tool_key: string;
  status: ToolProgressStatus;
}

export interface AgentDoneStreamEvent {
  type: "agent_done";
  response: ChatResponse;
}

export interface StreamErrorEvent {
  type: "stream_error";
  message: "The request outcome is uncertain because the streaming response could not be completed.";
  outcome: "uncertain";
}

export type ChatStreamEvent =
  | ToolProgressStreamEvent
  | AgentDoneStreamEvent
  | StreamErrorEvent;

export interface InitialMessageResponse {
  role: string;
  content: string;
}

// ---------------------------------------------------------------------------
// Saved conversations
// ---------------------------------------------------------------------------

export type ConversationState = "active" | "deleting";

export interface ConversationCreate {
  id: string;
  agent_mode: AgentMode;
  first_message: string;
}

export interface ConversationRename {
  title: string;
  expected_version: number;
}

export interface ConversationMetadata {
  id: string;
  agent_mode: AgentMode;
  title: string;
  version: number;
  state: ConversationState;
  created_at: string;
  updated_at: string;
}

export interface ConversationPage {
  items: ConversationMetadata[];
  next_cursor: string | null;
}

export interface ConversationTurn {
  sequence: number;
  message: string;
  display_message: string;
  answer: string | null;
  sources: Source[];
  web_sources: WebSource[];
  status: "running" | "completed" | "failed" | "interrupted";
  created_at: string;
  updated_at: string;
}

export interface ConversationTurnPage {
  items: ConversationTurn[];
  next_before_sequence: number | null;
  conversation_version: number;
}

export interface ConversationOperation {
  operation_id: string;
  action: ThreadAction;
  turn_sequence: number;
  status: "running" | "completed" | "failed" | "interrupted";
  response: ChatResponse | null;
  error_code: string | null;
  conversation_version: number;
}

// ---------------------------------------------------------------------------
// Cellar — inventory
// ---------------------------------------------------------------------------

export interface FilterOptions {
  wine_types: string[];
  countries: string[];
  locations: string[];
  producers: string[];
  min_vintage: number;
  max_vintage: number;
}

export type DrinkStatus = "hold" | "ready" | "past_peak" | "unknown";

export interface InventoryItem {
  wine_id: number;
  wine_name: string;
  producer_name: string | null;
  vintage: number | null;
  wine_type: string | null;
  varietal: string | null;
  appellation: string | null;
  vineyard: string | null;
  country: string | null;
  region_name: string | null;
  quantity: number;
  personal_rating: number | null;
  community_rating: number | null;
  do_like: boolean | null;
  drink_index: number | null;
  drink_status: DrinkStatus;
  drink_from_year: number | null;
  drink_to_year: number | null;
  drink_window_source: string | null;
  location: string | null;
  bin: string | null;
  purchase_date: string | null;
  purchase_price: number | null;
  valuation_price: number | null;
  currency: string | null;
  description: string | null;
  producer_description: string | null;
  producer_id: number | null;
  bottle_note: string | null;
  last_tasted_date: string | null;
  like_votes: number | null;
  like_percentage: number | null;
  q_purchased: number;
  q_consumed: number;
  q_quantity: number;
  created_at: string | null;
}

export interface InventoryResponse {
  items: InventoryItem[];
  total_wines: number;
  total_bottles: number;
  filter_options: FilterOptions;
}

/** Query parameters accepted by GET /api/cellar/inventory */
export interface InventoryFilters {
  wine_type?: string;
  country?: string;
  producer?: string;
  location?: string;
  min_vintage?: number;
  max_vintage?: number;
  rating_filter?: string;
  search?: string;
  sort_by?: string;
}

// ---------------------------------------------------------------------------
// Cellar — stats
// ---------------------------------------------------------------------------

export interface WineTypeCount {
  wine_type: string;
  unique_wines: number;
  bottles: number;
}

export interface CountryCount {
  country: string | null;
  unique_wines: number;
  bottles: number;
}

export interface CellarOverview {
  total_bottles: number;
  unique_wines: number;
  by_type: WineTypeCount[];
  by_country: CountryCount[];
}

export interface DrinkingWindowStats {
  ready_to_drink: number;
  to_hold: number;
  unknown: number;
}

export interface CurrencyValue {
  currency: string;
  total_value: number;
  wines_with_price: number;
}

export interface CellarValueStats {
  by_currency: CurrencyValue[];
  bottles_without_price: number;
}

export interface DrinkNextItem {
  wine_id: number;
  wine_name: string;
  producer_name: string | null;
  vintage: number | null;
  wine_type: string | null;
  varietal: string | null;
  region_name: string | null;
  country: string | null;
  quantity: number;
  q_quantity: number;
  q_purchased: number;
  drink_index: number | null;
  drink_status: DrinkStatus;
  drink_from_year: number | null;
  drink_to_year: number | null;
  personal_rating: number | null;
  community_rating: number | null;
  location: string | null;
}

export interface DrinkNextResponse {
  by_type: Record<string, DrinkNextItem[]>;
  total_wines: number;
}

// ---------------------------------------------------------------------------
// Cellar — combined stats response
// ---------------------------------------------------------------------------

export interface CellarStatsResponse {
  overview: CellarOverview;
  drinking_stats: DrinkingWindowStats;
  value_stats: CellarValueStats;
}

// ---------------------------------------------------------------------------
// Cellar — charts
// ---------------------------------------------------------------------------

export interface ChartDataResponse {
  wine_type_distribution: Record<string, unknown>[];
  country_distribution: Record<string, unknown>[];
  varietal_distribution: Record<string, unknown>[];
  region_distribution: Record<string, unknown>[];
  drinking_window_wines: Record<string, unknown>;
  cellar_size_over_time: Record<string, unknown>[];
  top_rated: Record<string, unknown>[];
  /** Bottle counts by vintage year for all in-cellar wines. */
  vintage_distribution: Record<string, unknown>[];
  /** Personal-rating tier counts for rated in-cellar wines. */
  rating_distribution: Record<string, unknown>[];
  /** Bottle counts bucketed by wine age range. */
  wine_age_distribution: Record<string, unknown>[];
}

// ---------------------------------------------------------------------------
// Cellar — sync
// ---------------------------------------------------------------------------

export interface SyncResponse {
  success: boolean;
  wines_processed: number;
  wines_imported: number;
  bottles_processed: number;
  bottles_imported: number;
  producers_created: number;
  regions_created: number;
  errors: string[];
  error_message: string | null;
}

// ---------------------------------------------------------------------------
// Cellar — Shopping List
// ---------------------------------------------------------------------------

export type ShoppingListIdentityKind = "catalogue" | "manual";
export type ShoppingListPriority = "normal" | "high";
export type ShoppingListStatus = "wanted" | "purchased";

export interface ShoppingListItem {
  id: number;
  wine_id: number | null;
  identity_kind: ShoppingListIdentityKind;
  catalogue_identity_id: number | null;
  link_available: boolean;
  name: string;
  vintage: number | null;
  quantity: number;
  priority: ShoppingListPriority;
  notes: string | null;
  retailer_url: string | null;
  status: ShoppingListStatus;
  version: number;
  created_at: string;
  updated_at: string;
  purchased_at: string | null;
}

export interface ShoppingListPage {
  items: ShoppingListItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface ShoppingListFilters {
  status?: ShoppingListStatus;
  search?: string;
  limit?: number;
  offset?: number;
}

interface ShoppingListCreateFields {
  quantity?: number;
  priority?: ShoppingListPriority;
  notes?: string | null;
  retailer_url?: string | null;
}

export type ShoppingListCreateRequest =
  | (ShoppingListCreateFields & { identity_kind: "catalogue"; wine_id: number })
  | (ShoppingListCreateFields & {
      identity_kind: "manual";
      name: string;
      vintage?: number | null;
    });

export interface ShoppingListPatchRequest {
  expected_version: number;
  name?: string;
  vintage?: number | null;
  quantity?: number;
  priority?: ShoppingListPriority;
  notes?: string | null;
  retailer_url?: string | null;
  status?: ShoppingListStatus;
}

export interface ShoppingListDeleteResponse {
  id: number;
  deleted_version: number;
}

export interface ShoppingListCatalogueOption {
  id: number;
  name: string;
  vintage: number | null;
  producer: string | null;
  bottle_size: string;
}

export interface ShoppingListCatalogueOptions {
  items: ShoppingListCatalogueOption[];
  has_more: boolean;
  limit: number;
  offset: number;
}

// ---------------------------------------------------------------------------
// Taste profile — overview
// ---------------------------------------------------------------------------

export interface TasteOverviewResponse {
  avg_rating: number | null;
  wines_rated: number;
  favorite_type: string;
  highly_rated_count: number;
  highly_rated_pct: number;
}

// ---------------------------------------------------------------------------
// Taste profile — rating distribution
// ---------------------------------------------------------------------------

export interface RatingBucket {
  range: string;
  count: number;
}

export interface RatingDistributionResponse {
  buckets: RatingBucket[];
  total: number;
}

// ---------------------------------------------------------------------------
// Taste profile — wine types
// ---------------------------------------------------------------------------

export interface WineTypeStats {
  wine_type: string;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  most_recent_date: string | null;
}

export interface WineTypesResponse {
  types: WineTypeStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — varietals
// ---------------------------------------------------------------------------

export interface VarietalStats {
  varietal: string;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
}

export interface VarietalsResponse {
  varietals: VarietalStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — producers
// ---------------------------------------------------------------------------

export interface ProducerStats {
  producer_name: string;
  country: string | null;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  best_wine_id: number | null;
  best_wine_name: string | null;
  best_wine_vintage: number | null;
  best_wine_producer_name: string | null;
}

export interface ProducersResponse {
  producers: ProducerStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — regions
// ---------------------------------------------------------------------------

export interface RegionStats {
  region_name: string;
  country: string | null;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  best_wine_id: number | null;
  best_wine_name: string | null;
  best_wine_vintage: number | null;
  best_wine_producer_name: string | null;
}

export interface RegionsResponse {
  regions: RegionStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — countries
// ---------------------------------------------------------------------------

export interface CountryStats {
  country: string;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  best_wine_id: number | null;
  best_wine_name: string | null;
  best_wine_vintage: number | null;
  best_wine_producer_name: string | null;
}

export interface CountriesResponse {
  countries: CountryStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — vintages
// ---------------------------------------------------------------------------

export interface VintageStats {
  vintage: number;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  best_wine_id: number | null;
  best_wine_name: string | null;
  best_wine_vintage: number | null;
  best_wine_producer_name: string | null;
}

export interface VintagesResponse {
  vintages: VintageStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — appellations
// ---------------------------------------------------------------------------

export interface AppellationStats {
  appellation: string;
  country: string | null;
  wines_tasted: number;
  avg_rating: number | null;
  highest_rating: number | null;
  best_wine_id: number | null;
  best_wine_name: string | null;
  best_wine_vintage: number | null;
  best_wine_producer_name: string | null;
}

export interface AppellationsResponse {
  appellations: AppellationStats[];
}

// ---------------------------------------------------------------------------
// Taste profile — rating trends
// ---------------------------------------------------------------------------

export interface RatingTrendPoint {
  month: string;
  avg_rating: number;
  wines_count: number;
}

export interface RatingTrendsResponse {
  points: RatingTrendPoint[];
  trend: string | null;
}

// ---------------------------------------------------------------------------
// Taste profile — consumed wines
// ---------------------------------------------------------------------------

export interface ConsumedWineItem {
  wine_id: number | null;
  bottle_id: number | null;
  wine_name: string;
  producer_name: string | null;
  vintage: number | null;
  wine_type: string | null;
  varietal: string | null;
  country: string | null;
  region_name: string | null;
  consumed_date: string | null;
  personal_rating: number | null;
  community_rating: number | null;
  rating_description: string | null;
  tasting_notes: string | null;
}

export interface ConsumedFilterOptions {
  wine_types: string[];
  countries: string[];
  producers: string[];
  min_vintage: number;
  max_vintage: number;
}

export interface ConsumedWinesResponse {
  items: ConsumedWineItem[];
  total: number;
  filter_options: ConsumedFilterOptions;
}

/** Query parameters accepted by GET /api/taste-profile/consumed */
export interface ConsumedWinesFilters {
  wine_type?: string;
  country?: string;
  producer?: string;
  min_vintage?: number;
  max_vintage?: number;
  rating_filter?: string;
  search?: string;
  sort_by?: string;
  limit?: number;
}

// ---------------------------------------------------------------------------
// Taste profile — declared preferences
// ---------------------------------------------------------------------------

export type PreferenceSubjectKind =
  | "grape"
  | "region"
  | "producer"
  | "wine_style"
  | "price_ceiling";

export type PreferenceStance = "like" | "dislike" | "avoid";

export type WineStyle =
  | "red"
  | "white"
  | "rose"
  | "sparkling"
  | "dessert"
  | "fortified";

export type PreferenceCurrency = "EUR" | "RON" | "USD" | "GBP" | "CHF";

export type PreferenceCreateRequest =
  | {
      subject_kind: "grape" | "region" | "producer";
      stance: PreferenceStance;
      value: string;
    }
  | {
      subject_kind: "wine_style";
      stance: PreferenceStance;
      value: WineStyle;
    }
  | {
      subject_kind: "price_ceiling";
      price_amount: string;
      currency: PreferenceCurrency;
    };

export type PreferencePatchRequest =
  | {
      expected_version: number;
      stance: PreferenceStance;
    }
  | {
      expected_version: number;
      price_amount: string;
      currency: PreferenceCurrency;
    };

export interface PreferenceResponse {
  id: number;
  subject_kind: PreferenceSubjectKind;
  stance: PreferenceStance | null;
  normalized_value: string;
  display_value: string | null;
  price_amount: string | null;
  currency: PreferenceCurrency | null;
  provenance: "explicit_user";
  version: number;
  created_at: string;
  updated_at: string;
}

export interface PreferenceListResponse {
  items: PreferenceResponse[];
  total: number;
  max_items: number;
}

export interface PreferenceOptionsResponse {
  subject_kinds: PreferenceSubjectKind[];
  stances: PreferenceStance[];
  grapes: string[];
  regions: string[];
  producers: string[];
  wine_styles: WineStyle[];
  currencies: PreferenceCurrency[];
  max_items: number;
}

export interface PreferenceDeleteResponse {
  id: number;
  deleted_version: number;
}

export interface PreferenceResetRequest {
  confirm: true;
  expected_count: number;
}

export interface PreferenceResetResponse {
  deleted_count: number;
}

// ---------------------------------------------------------------------------
// Wine detail
// ---------------------------------------------------------------------------

export interface BottleDetail {
  id: number;
  quantity: number;
  status: string;
  location: string | null;
  bin: string | null;
  purchase_date: string | null;
  purchase_price: number | null;
  valuation_price: number | null;
  currency: string;
  store_name: string | null;
  consumed_date: string | null;
  bottle_note: string | null;
}

export interface GrapeDetail {
  id: number;
  name: string;
  description: string | null;
}

export interface VintageExperience {
  wine_id: number;
  vintage: number | null;
  personal_rating: number | null;
  do_like: boolean | null;
  is_defective: boolean;
  tasting_notes: string | null;
  last_tasted_date: string | null;
}

export interface WineDetailResponse {
  grapes: GrapeDetail[];
  id: number;
  source: string;
  external_id: string | null;
  wine_name: string;
  vintage: number | null;
  wine_type: string;
  varietal: string | null;
  designation: string | null;
  appellation: string | null;
  vineyard: string | null;
  bottle_size: string;
  drink_from_year: number | null;
  drink_to_year: number | null;
  drink_index: number | null;
  drink_status: DrinkStatus;
  drink_window_source: string | null;
  description: string | null;
  producer_description: string | null;
  producer_id: number | null;
  producer_name: string | null;
  region_id: number | null;
  region_name: string | null;
  region_description: string | null;
  country: string | null;
  personal_rating: number | null;
  community_rating: number | null;
  do_like: boolean | null;
  is_defective: boolean | null;
  tasting_notes: string | null;
  last_tasted_date: string | null;
  vintage_experiences: VintageExperience[];
  q_purchased: number;
  q_quantity: number;
  q_consumed: number;
  bottles: BottleDetail[];
  owned_quantity: number;
  created_at: string | null;
  updated_at: string | null;
}

/** Response from POST /api/wines/:id/description */
export interface DescriptionResponse {
  success: boolean;
  description: string | null;
  drink_from_year: number | null;
  drink_to_year: number | null;
  error?: string | null;
}
