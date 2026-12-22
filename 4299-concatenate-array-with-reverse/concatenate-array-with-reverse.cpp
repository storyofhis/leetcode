class Solution {
private:
    void reverse(vector<int>& nums) {
        int left = 0;
        int right = nums.size() - 1;
        while (left < right) {
            swap(nums[left++], nums[right--]);
        }
    }
public:
    vector<int> concatWithReverse(vector<int>& nums) {
        vector<int> temp(nums);
        reverse(temp);

        // vector<int> result(nums.size() + temp.size());
        // merge(nums.begin(), nums.end(), temp.begin(), temp.end(), result.begin());

        vector<int> result(nums);
        result.insert(result.end(), temp.begin(), temp.end());

        return result;
    }
};