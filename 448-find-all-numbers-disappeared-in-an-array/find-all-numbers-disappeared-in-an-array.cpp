class Solution {
public:
    vector<int> findDisappearedNumbers(vector<int>& nums) {
        set<int> s;
        for (int num : nums) {
            s.insert(num);
        }

        vector<int> ans;
        for (int i = 1; i < nums.size() + 1; i++) {
            if (!s.contains(i)) {
                ans.push_back(i);
            }
        }

        return ans;
    }
};