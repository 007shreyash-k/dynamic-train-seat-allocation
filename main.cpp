#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

// ============================================================================
// 1. Segment Tree with Lazy Propagation (Station Leg Seat Availability)
// Route has num_stations stations (0 .. num_stations - 1) and
// num_legs = num_stations - 1 segments, where leg i connects station i to i+1.
// ============================================================================
class SeatSegmentTree {
private:
    int num_legs;
    int initial_capacity;
    vector<int> tree;
    vector<int> lazy;

    void build(int node, int start, int end) {
        if (start == end) {
            tree[node] = initial_capacity;
            return;
        }
        int mid = start + (end - start) / 2;
        build(2 * node, start, mid);
        build(2 * node + 1, mid + 1, end);
        tree[node] = min(tree[2 * node], tree[2 * node + 1]);
    }

    void push(int node, int start, int end) {
        if (lazy[node] != 0) {
            tree[node] += lazy[node];
            if (start != end) {
                lazy[2 * node] += lazy[node];
                lazy[2 * node + 1] += lazy[node];
            }
            lazy[node] = 0;
        }
    }

    int query_min(int node, int start, int end, int l, int r) {
        push(node, start, end);
        if (r < start || end < l) {
            return numeric_limits<int>::max();
        }
        if (l <= start && end <= r) {
            return tree[node];
        }
        int mid = start + (end - start) / 2;
        int left_min = query_min(2 * node, start, mid, l, r);
        int right_min = query_min(2 * node + 1, mid + 1, end, l, r);
        return min(left_min, right_min);
    }

    void update_range(int node, int start, int end, int l, int r, int delta) {
        push(node, start, end);
        if (r < start || end < l) {
            return;
        }
        if (l <= start && end <= r) {
            lazy[node] += delta;
            push(node, start, end);
            return;
        }
        int mid = start + (end - start) / 2;
        update_range(2 * node, start, mid, l, r, delta);
        update_range(2 * node + 1, mid + 1, end, l, r, delta);
        tree[node] = min(tree[2 * node], tree[2 * node + 1]);
    }

public:
    SeatSegmentTree(int legs, int capacity)
        : num_legs(max(1, legs)),
          initial_capacity(max(1, capacity)),
          tree(4 * max(1, legs) + 4, 0),
          lazy(4 * max(1, legs) + 4, 0) {
        build(1, 0, num_legs - 1);
    }

    // Query minimum available seats across legs [l, r] in O(log N)
    int min_seats_in_range(int l, int r) {
        if (l > r || l < 0 || r >= num_legs) return 0;
        return query_min(1, 0, num_legs - 1, l, r);
    }

    // Add delta (e.g., -seats for booking, +seats for cancellation) to legs [l, r] in O(log N)
    void adjust_range(int l, int r, int delta) {
        if (l > r || l < 0 || r >= num_legs) return;
        update_range(1, 0, num_legs - 1, l, r, delta);
    }

    // Print current available seats per leg for CLI inspection
    void print_legs() {
        cout << "\n--- Current Seat Availability by Leg ---\n";
        for (int i = 0; i < num_legs; ++i) {
            int avail = min_seats_in_range(i, i);
            cout << "  Leg S" << i << " -> S" << (i + 1)
                 << ": " << avail << " / " << initial_capacity << " seats available\n";
        }
    }

    int capacity() const { return initial_capacity; }
    int legs() const { return num_legs; }
};

// ============================================================================
// 2. Booking & Waitlist Models + Min-Heap Priority Queue
// Smaller 'rank_key' means higher priority to be promoted first.
// ============================================================================
struct BookingRecord {
    int id;
    string passenger;
    int start_station;
    int end_station;
    int seats;
    double fare_paid;
    bool confirmed;
};

struct WaitlistRequest {
    int booking_id;
    int sequence_order; // Lower = arrived earlier (FIFO tie-breaker)
    int priority_tier;  // Lower = higher priority (1: Senior/Medical, 2: Priority, 3: General)
    string passenger;
    int start_station;
    int end_station;
    int seats;
};

struct WaitlistComparator {
    bool operator()(const WaitlistRequest& a, const WaitlistRequest& b) const {
        if (a.priority_tier != b.priority_tier) {
            return a.priority_tier > b.priority_tier; // Min-heap on priority_tier
        }
        return a.sequence_order > b.sequence_order; // Earlier arrival first
    }
};

// ============================================================================
// 3. Dynamic Fare Engine
// Fare = BaseFare * (1 + alpha * occupancy_ratio + beta * urgency_factor)
// ============================================================================
class DynamicFareEngine {
private:
    double fare_per_leg;
    double alpha;         // Weight for segment occupancy pressure
    double beta;          // Weight for departure urgency (0.0 to 1.0)
    double urgency_factor;

public:
    DynamicFareEngine(double base_per_leg = 50.0, double alpha_w = 0.6, double beta_w = 0.25, double urgency = 0.5)
        : fare_per_leg(base_per_leg), alpha(alpha_w), beta(beta_w), urgency_factor(clamp(urgency, 0.0, 1.0)) {}

    double calculate_seat_fare(int leg_count, int min_available_seats, int total_capacity) const {
        int safe_legs = max(1, leg_count);
        int safe_cap = max(1, total_capacity);
        int clamped_avail = max(0, min(min_available_seats, safe_cap));

        double occupancy_ratio = 1.0 - (static_cast<double>(clamped_avail) / static_cast<double>(safe_cap));
        double base_ticket = fare_per_leg * static_cast<double>(safe_legs);
        double multiplier = 1.0 + (alpha * occupancy_ratio) + (beta * urgency_factor);
        return base_ticket * multiplier;
    }

    void set_urgency(double u) {
        urgency_factor = clamp(u, 0.0, 1.0);
    }

    double get_urgency() const { return urgency_factor; }
};

// ============================================================================
// 4. Booking Engine Coordinating Segment Tree, Fare Engine & Waitlist Heap
// ============================================================================
class TrainBookingSystem {
private:
    int num_stations;
    SeatSegmentTree seg_tree;
    DynamicFareEngine fare_engine;
    priority_queue<WaitlistRequest, vector<WaitlistRequest>, WaitlistComparator> waitlist_heap;
    unordered_map<int, BookingRecord> bookings;
    int next_booking_id = 1001;
    int next_sequence = 1;

    bool valid_stations(int src, int dst) const {
        return src >= 0 && dst < num_stations && src < dst;
    }

    // Attempt to promote eligible entries from the min-heap after a cancellation
    void process_waitlist() {
        vector<WaitlistRequest> deferred;

        while (!waitlist_heap.empty()) {
            WaitlistRequest req = waitlist_heap.top();
            waitlist_heap.pop();

            auto it = bookings.find(req.booking_id);
            if (it == bookings.end() || it->second.confirmed) {
                continue; // Already cancelled or promoted
            }

            int l = req.start_station;
            int r = req.end_station - 1;
            int avail = seg_tree.min_seats_in_range(l, r);

            if (avail >= req.seats) {
                double fare = fare_engine.calculate_seat_fare(
                    req.end_station - req.start_station, avail, seg_tree.capacity()) * req.seats;
                seg_tree.adjust_range(l, r, -req.seats);

                it->second.confirmed = true;
                it->second.fare_paid = fare;

                cout << "  [AUTO-PROMOTED] Booking #" << req.booking_id
                     << " (" << req.passenger << ") confirmed for S"
                     << req.start_station << " -> S" << req.end_station
                     << " | Fare: Rs." << fixed << setprecision(2) << fare << "\n";
            } else {
                deferred.push_back(req);
            }
        }

        for (const auto& item : deferred) {
            waitlist_heap.push(item);
        }
    }

public:
    TrainBookingSystem(int stations, int capacity_per_leg, double base_fare_per_leg)
        : num_stations(max(2, stations)),
          seg_tree(max(1, stations - 1), max(1, capacity_per_leg)),
          fare_engine(base_fare_per_leg) {}

    void check_quote(int src, int dst, int seats) {
        if (!valid_stations(src, dst) || seats <= 0) {
            cout << "Invalid station range or seat count.\n";
            return;
        }
        int avail = seg_tree.min_seats_in_range(src, dst - 1);
        double unit_fare = fare_engine.calculate_seat_fare(dst - src, avail, seg_tree.capacity());
        cout << "\nRoute S" << src << " -> S" << dst
             << " | Min available seats on range: " << avail
             << " | Dynamic fare/seat: Rs." << fixed << setprecision(2) << unit_fare
             << " (Total for " << seats << ": Rs." << (unit_fare * seats) << ")\n";
    }

    void book_ticket(const string& passenger, int src, int dst, int seats, int priority_tier = 3) {
        if (!valid_stations(src, dst) || seats <= 0) {
            cout << "Invalid route or seat count.\n";
            return;
        }
        if (seats > seg_tree.capacity()) {
            cout << "Requested seats exceed total coach capacity (" << seg_tree.capacity() << ").\n";
            return;
        }

        int l = src;
        int r = dst - 1;
        int avail = seg_tree.min_seats_in_range(l, r);
        int id = next_booking_id++;

        if (avail >= seats) {
            double total_fare = fare_engine.calculate_seat_fare(dst - src, avail, seg_tree.capacity()) * seats;
            seg_tree.adjust_range(l, r, -seats);

            bookings[id] = BookingRecord{id, passenger, src, dst, seats, total_fare, true};
            cout << "  [CONFIRMED] Booking #" << id << " for " << passenger
                 << " (S" << src << " -> S" << dst << ", " << seats << " seat(s))"
                 << " | Fare: Rs." << fixed << setprecision(2) << total_fare << "\n";
        } else {
            double est_fare = fare_engine.calculate_seat_fare(dst - src, 0, seg_tree.capacity()) * seats;
            bookings[id] = BookingRecord{id, passenger, src, dst, seats, est_fare, false};

            waitlist_heap.push(WaitlistRequest{
                id, next_sequence++, clamp(priority_tier, 1, 3), passenger, src, dst, seats});

            cout << "  [WAITLISTED] Only " << avail << " seat(s) available on S" << src << " -> S" << dst << ".\n"
                 << "  Added Booking #" << id << " (" << passenger << ", Priority Tier "
                 << clamp(priority_tier, 1, 3) << ") to Min-Heap waitlist.\n";
        }
    }

    void cancel_ticket(int booking_id) {
        auto it = bookings.find(booking_id);
        if (it == bookings.end()) {
            cout << "Booking #" << booking_id << " not found.\n";
            return;
        }

        BookingRecord& rec = it->second;
        if (rec.seats == 0) {
            cout << "Booking #" << booking_id << " is already cancelled.\n";
            return;
        }

        if (rec.confirmed) {
            seg_tree.adjust_range(rec.start_station, rec.end_station - 1, rec.seats);
            cout << "  [CANCELLED] Confirmed Booking #" << booking_id
                 << " (" << rec.passenger << "). Released " << rec.seats
                 << " seat(s) on S" << rec.start_station << " -> S" << rec.end_station << ".\n";
            rec.confirmed = false;
            rec.seats = 0;
            process_waitlist();
        } else {
            cout << "  [CANCELLED] Waitlisted Booking #" << booking_id << " removed.\n";
            rec.seats = 0;
        }
    }

    void print_legs() {
        seg_tree.print_legs();
    }

    void print_bookings() const {
        cout << "\n--- All Bookings ---\n";
        if (bookings.empty()) {
            cout << "  No bookings yet.\n";
            return;
        }
        for (const auto& [id, b] : bookings) {
            if (b.seats == 0) continue;
            cout << "  #" << id << " | " << b.passenger
                 << " | S" << b.start_station << " -> S" << b.end_station
                 << " | Seats: " << b.seats
                 << " | Status: " << (b.confirmed ? "CONFIRMED" : "WAITLISTED")
                 << " | Fare: Rs." << fixed << setprecision(2) << b.fare_paid << "\n";
        }
    }

    void print_waitlist() const {
        cout << "\n--- Min-Heap Waitlist Order (Highest Priority First) ---\n";
        auto copy_heap = waitlist_heap;
        int rank = 1;
        bool any = false;
        while (!copy_heap.empty()) {
            WaitlistRequest w = copy_heap.top();
            copy_heap.pop();
            auto it = bookings.find(w.booking_id);
            if (it == bookings.end() || it->second.confirmed || it->second.seats == 0) continue;
            any = true;
            cout << "  " << rank++ << ". Booking #" << w.booking_id
                 << " | " << w.passenger
                 << " | Tier " << w.priority_tier
                 << " | S" << w.start_station << " -> S" << w.end_station
                 << " | Seats: " << w.seats << "\n";
        }
        if (!any) {
            cout << "  Waitlist is empty.\n";
        }
    }

    void set_urgency(double u) {
        fare_engine.set_urgency(u);
        cout << "Departure urgency updated to " << fixed << setprecision(2) << fare_engine.get_urgency() << ".\n";
    }

    void run_demo_scenario() {
        cout << "\n=== Running Demo Scenario ===\n";
        book_ticket("Aarav", 0, 3, 2, 3);
        book_ticket("Diya", 1, 4, 1, 2);
        book_ticket("Rohan", 0, 2, 1, 3);
        book_ticket("Meera", 0, 4, 1, 1); // Waitlisted if capacity is full on a leg
        print_legs();
        print_waitlist();
        cout << "\nCancelling Booking #1001 (Aarav)...\n";
        cancel_ticket(1001);
        print_legs();
        print_waitlist();
    }
};

namespace {
void clear_stdin() {
    cin.clear();
    cin.ignore(numeric_limits<streamsize>::max(), '\n');
}

int read_int(const string& prompt) {
    int val;
    while (true) {
        cout << prompt;
        if (cin >> val) {
            clear_stdin();
            return val;
        }
        cout << "Please enter a valid integer.\n";
        clear_stdin();
    }
}

double read_double(const string& prompt) {
    double val;
    while (true) {
        cout << prompt;
        if (cin >> val) {
            clear_stdin();
            return val;
        }
        cout << "Please enter a valid number.\n";
        clear_stdin();
    }
}
} // namespace

int main() {
    cout << "=========================================================\n";
    cout << " Dynamic Train Seat & Fare Allocation System (C++17)\n";
    cout << "=========================================================\n";

    int stations = max(2, read_int("Enter number of stations on route (e.g., 5 for S0..S4): "));
    int capacity = max(1, read_int("Enter seat capacity per station leg (e.g., 3): "));
    double base_fare = max(1.0, read_double("Enter base fare per station leg in Rs. (e.g., 50): "));

    TrainBookingSystem system(stations, capacity, base_fare);

    while (true) {
        cout << "\n--- Menu ---\n"
             << "1. Check Dynamic Fare & Seat Availability\n"
             << "2. Book Ticket\n"
             << "3. Cancel Ticket (Triggers Min-Heap Waitlist Promotion)\n"
             << "4. View Seat Availability per Leg\n"
             << "5. View All Bookings\n"
             << "6. View Min-Heap Waitlist\n"
             << "7. Set Departure Urgency Factor (0.0 to 1.0)\n"
             << "8. Run Sample Demo Scenario\n"
             << "0. Exit\n";

        int choice = read_int("Select an option: ");

        if (choice == 0) {
            cout << "Exiting.\n";
            break;
        }

        switch (choice) {
            case 1: {
                int s = read_int("Start station index: ");
                int d = read_int("End station index: ");
                int k = read_int("Number of seats: ");
                system.check_quote(s, d, k);
                break;
            }
            case 2: {
                string name;
                cout << "Passenger name: ";
                getline(cin, name);
                if (name.empty()) name = "Passenger";
                int s = read_int("Start station index: ");
                int d = read_int("End station index: ");
                int k = read_int("Number of seats: ");
                int tier = read_int("Priority tier (1=High, 2=Medium, 3=General): ");
                system.book_ticket(name, s, d, k, tier);
                break;
            }
            case 3: {
                int id = read_int("Enter Booking ID to cancel (e.g., 1001): ");
                system.cancel_ticket(id);
                break;
            }
            case 4:
                system.print_legs();
                break;
            case 5:
                system.print_bookings();
                break;
            case 6:
                system.print_waitlist();
                break;
            case 7: {
                double u = read_double("Enter urgency factor (0.0 = far from departure, 1.0 = imminent): ");
                system.set_urgency(u);
                break;
            }
            case 8:
                system.run_demo_scenario();
                break;
            default:
                cout << "Invalid choice. Try again.\n";
                break;
        }
    }

    return 0;
}

